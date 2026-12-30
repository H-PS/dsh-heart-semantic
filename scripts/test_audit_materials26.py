"""Cross-check archived material admissions and reject provenance drift."""
from copy import deepcopy
import json
from unittest import TestCase

from scripts import audit_materials26 as study


def recount(rows, arm, natural):
    """Tally per distinct material, not just whether some text escaped."""
    out = dict(cases=0, exact=0, tp=0, fp=0, fn=0)
    for row in rows:
        if row["natural"] != natural:
            continue
        ids = row["got"][arm]
        expected = row["expected"]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate material")
        out["cases"] += 1
        out["exact"] += sorted(ids) == sorted(expected)
        for item in ids:
            key = "tp" if item in expected else "fp"
            out[key] += 1
        out["fn"] += sum(item not in ids for item in expected)
    return out


class MaterialsAuditTests(TestCase):
    def test_frozen_rows_and_independent_counts(self):
        cases = list(study.cases())
        self.assertEqual(32, len({item[0] for item in cases}))
        signed = json.loads((study.REPORT / "MATERIALS26-freeze.json").read_bytes())
        self.assertEqual(study.freeze(), signed)
        before = json.loads((study.REPORT / "MATERIALS26-before-pin.json").read_bytes())
        for state in ("before", "after"):
            with self.subTest(state=state):
                path = study.REPORT / f"MATERIALS26-{state}.json"
                data = json.loads(path.read_bytes())
                self.assertEqual(data["protocol"], signed)
                self.assertEqual(data["dependency_digest"], study.digest({**before, **data["changed"]}))
                if state == "before":
                    self.assertFalse(data["changed"])
                for case, row in zip(cases, data["rows"], strict=True):
                    name, _, frames, expected = case
                    self.assertEqual((name, frames is None, expected),
                                     (row["name"], row["natural"], row["expected"]))
                    self.assertEqual(set(study.ARMS), set(row["got"]))
                for arm in study.ARMS:
                    for group in ("natural", "controlled"):
                        self.assertEqual(data[group][arm], recount(data["rows"], arm, group == "natural"))

    def test_side_branch_with_losses_cannot_count_as_exact(self):
        rows = [dict(natural=False, expected=["kept", "lost"], got=dict(pas=["kept", "extra"]))]
        self.assertEqual(recount(rows, "pas", False), dict(cases=1, exact=0, tp=1, fp=1, fn=1))
        rows[0]["got"]["pas"].append("kept")
        with self.assertRaises(ValueError):
            recount(rows, "pas", False)

    def test_wrong_emoji_offset_source_revision_cost_and_duplicate_cannot_pass(self):
        active = [study.record("omitted", "借"), *study.pair()]
        view = dict(context=[dict(turn=1, text=active[1]["text"])], used_utf16=10,
                    association=[dict(earlier=[1, 5, 9], now=[2, 5, 9])],
                    sources=[dict(id="a", version=1, speaker=study.SELF)])
        self.assertEqual(study.check_arm(active, view, "bounded"), ["a"])
        for name in ("emoji", "owner", "revision", "budget", "repeat", "turn", "text"):
            bad = deepcopy(view)
            if name == "emoji":
                bad["association"][0]["earlier"] = [1, 4, 8]
            elif name == "owner":
                bad["sources"][0]["speaker"] = "visitor"
            elif name == "revision":
                bad["sources"][0]["version"] = 2
            elif name == "budget":
                bad["used_utf16"] -= 1
            elif name == "repeat":
                for key in bad:
                    bad[key] *= 2
            elif name == "turn":
                bad["context"][0]["turn"] = 0
            else:
                bad["context"][0]["text"] = active[2]["text"]
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.check_arm(active, bad, "bounded")


def profile(state):
    """Measure a whole case across three public calls. Run on an isolated Linux tree."""
    from math import ceil
    from resource import getrusage, RUSAGE_SELF
    from time import perf_counter_ns, process_time_ns
    import sys

    study.require(sys.platform == "linux" and state in ("before", "after"), "bad profile setting")
    archive = json.loads((study.REPORT / f"MATERIALS26-{state}.json").read_bytes())
    study.require(archive == study.run(), "unexpected replay result")
    cases = list(study.cases())
    observations = []
    for _ in range(5):
        for case, expected in zip(cases, archive["rows"], strict=True):
            wall, cpu = perf_counter_ns(), process_time_ns()
            row = study.observe(case)
            observations.append((perf_counter_ns() - wall, process_time_ns() - cpu))
            study.require(row == expected, "observation changed while timing")
    study.require(archive == study.run(), "unexpected input drift")
    summary = dict(count=len(observations), dependency_digest=archive["dependency_digest"],
                   peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    for name, series in zip(("wall", "cpu"), zip(*observations, strict=True), strict=True):
        values = sorted(series)
        for p in (50, 95, 99):
            summary[f"{name}_p{p}_ms"] = round(values[ceil(p * len(values) / 100)-1] / 1e6, 3)
        if name == "wall":
            summary["cases_per_second"] = round(len(values) * 1e9 / sum(values), 2)
    return summary



def isolate(state, commit):
    """Rebuild the pinned semantic tree only. No checkout or working-tree changes."""
    from hashlib import sha256
    import os
    from pathlib import Path
    import re
    import shutil
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    study.require(state in ("before", "after") and re.fullmatch("[0-9a-f]{40}", commit),
                  "expected stage and full commit")
    base = study.REPORT / "MATERIALS26-before-pin.json"
    archive = study.REPORT / f"MATERIALS26-{state}.json"
    data = json.loads(archive.read_bytes())
    study.require(study.checksum(base) == "1329ad79ed44c46c1b312cffab145538e481782986eabc51816ce7ef62437321",
                  "unrecognized dependency list")
    pin = json.loads(base.read_bytes())
    study.require(data["changed"].keys() <= pin.keys(), "unregistered dependency")
    pin.update(data["changed"])
    study.require(data["dependency_digest"] == study.digest(pin), "incorrect dependency hash")
    queries = "".join(f"{commit}:{path}\n" for path in pin)
    stream = subprocess.check_output(["git", "cat-file", "--batch"], cwd=study.ROOT,
                                     input=queries.encode("ascii"))
    with TemporaryDirectory(prefix="audit26-") as temp:
        tree = Path(temp)
        for path, expected in pin.items():
            header, _, rest = stream.partition(b"\n")
            fields = header.split()
            study.require(len(fields) == 3 and fields[1] == b"blob", "missing dependency")
            size = int(fields[2])
            payload, stream = rest[:size], rest[size+1:]
            study.require(sha256(payload).hexdigest() == expected, "dependency drift")
            target = tree / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
        study.require(not stream, "unexpected response")
        for path in (Path(__file__).resolve(), Path(study.__file__).resolve(), base, archive,
                     study.REPORT / "MATERIALS26-freeze.json"):
            target = tree / path.relative_to(study.ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        env = dict(os.environ, PYTHONPATH="", PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1")
        return json.loads(subprocess.check_output(
            [sys.executable, "-B", "-m", "scripts.test_audit_materials26", state],
            cwd=tree, env=env))


if __name__ == "__main__":
    import sys
    result = profile(sys.argv[1]) if len(sys.argv) == 2 else isolate(*sys.argv[1:])
    print(json.dumps(result, sort_keys=True, indent=2))
