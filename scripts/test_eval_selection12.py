"""Independent scoring checks. Set S90_SELECTION12_AUDIT=1 to replay the pinned reference."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import eval_selection12 as probe
else:
    import eval_selection12 as probe


P, Q, LOCAL, OLD = (1, 2, 3), (1, 3, 4), (1, 0, 2), (0, 0, 1)
TURNS = [{"speaker": "assistant", "text": "ab"}, {"speaker": "user", "text": "😀xy"}]


def event(p=P, arg=None):
    return dict(predicate=p, arguments=[] if arg is None else [dict(role="theme", span=arg)],
                factuality="asserted", source="speaker", negated=False, quoted=False, hypothetical=False)


def sample(*events):
    return dict(turns=TURNS, domain="unit", condition="unit", events=list(events))


def output(*events, proposals=(), pool=()):
    triples = [dict(a, predicate=e["predicate"]) for e in events for a in e["arguments"]]
    return dict(schema="heart.semantic.v1", events=list(events), triples=triples,
                candidates=[dict(predicate=k) for k in proposals],
                argument_candidates=[dict(predicate=k, role="theme", span=s) for k, s in pool])


def metrics(row, prediction):
    return probe.score([row], [prediction])["overall"]


class GeometryAndSets(unittest.TestCase):
    def test_utf16(self):
        self.assertEqual(probe.span(list(LOCAL), TURNS), LOCAL)
        for bad in [(1, 1, 2), (1, 0, 1), (0, 1, 1), (False, 0, 1), (2, 0, 1),
                    (-1, 1, 2), (1, 0, 5), (1, 0.0, 2)]:
            with self.assertRaises(ValueError):
                probe.span(bad, TURNS)

    def test_focus_only(self):
        m = metrics(sample(), output(event(OLD), proposals=[OLD]))
        self.assertEqual((m["turn_exact"], m["false_alarm"], m["candidate"]["pred"]), (1, 0, 0))
        self.assertIsNone(m["history_wrong_rate"])
        self.assertIsNone(m["predicate"]["f1"])

    def test_no_vacuous_empty_frame(self):
        for result in (output(), output(event(Q))):
            m = metrics(sample(event()), result)
            self.assertEqual((m["complete"], m["empty"]["tp"], m["turn_exact"]), (0, 0, 0))
        self.assertEqual(m["spurious_empty"], 1)

    def test_empty_partition(self):
        row = sample(event(), event(Q, LOCAL))
        m = metrics(row, output(event(), event(Q), pool=[(P, LOCAL)]))
        self.assertEqual(m["anchored_empty"], 1)
        self.assertEqual(m["empty_by_pool"]["with_pool"]["tp"], 1)
        self.assertEqual(m["empty_by_pool"]["without_pool"]["pred"], 1)
        self.assertEqual(m["empty"]["precision"], 0.5)
        self.assertEqual(m["complete"], 1)

    def test_empty_filled(self):
        m = metrics(sample(event()), output(event(arg=LOCAL)))
        self.assertEqual((m["empty_filled"], m["complete"], m["predicate"]["tp"]), (1, 0, 1))

    def test_negative_is_per_turn(self):
        m = metrics(sample(), output(event(), event(Q, OLD)))
        self.assertEqual((m["false_alarm"], m["false_events"], m["wrong"]), (1, 2, 1))
        self.assertEqual(m["false_history"], 1)
        self.assertEqual(m["history_wrong_rate"], 1.0)

    def test_history_exact_binding(self):
        for wrong in (event(Q, OLD), event(P, (0, 1, 2))):
            m = metrics(sample(event(P, OLD)), output(wrong))
            self.assertEqual((m["wrong"], m["history"]["tp"]), (1, 0))
        right = metrics(sample(event(P, OLD)), output(event(P, OLD)))
        self.assertEqual((right["wrong"], right["history"]["tp"]), (0, 1))

    def test_extra_frame_vs_fact_error(self):
        m = metrics(sample(event()), output(event(), event(Q)))
        self.assertEqual((m["strict"], m["turn_exact"]), (1, 0))
        m = metrics(sample(event()), output(dict(event(), negated=True)))
        self.assertEqual((m["complete"], m["strict"], m["turn_exact"]), (1, 0, 0))

    def test_pools_deduplicate_predictions_do_not(self):
        m = metrics(sample(event(P, LOCAL)), output(event(P, LOCAL), proposals=[P, P],
                                                   pool=[(P, LOCAL), (P, LOCAL)]))
        self.assertEqual((m["candidate"]["pred"], m["oracle"]["pred"]), (1, 1))
        for bad in (output(event(), event()), dict(output(event(P, LOCAL)), triples=[])):
            with self.assertRaises(ValueError):
                metrics(sample(), bad)

    def test_misses_partition(self):
        row = sample(event(P, OLD))
        for result, key in [(output(), "no_proposal"), (output(proposals=[P]), "not_selected"),
                            (output(event(), proposals=[P]), "no_link"),
                            (output(event(), proposals=[P], pool=[(P, OLD)]), "wrong_selection")]:
            misses = metrics(row, result)["missed_roles"]
            self.assertEqual((misses[key], sum(misses.values())), (1, 1))

    def test_micro_counts_and_order(self):
        rows = [sample(event()), sample()]
        results = [output(event()), output(event(), event(Q))]
        m = probe.score(rows, results)
        self.assertEqual(m["overall"]["predicate"]["f1"], 0.5)
        self.assertEqual(m["overall"]["exact_rate"], 0.5)
        results[1]["events"].reverse()
        self.assertEqual(probe.score(rows, results), m)
        with self.assertRaises(ValueError):
            probe.score(rows, results[:1])


class FreezeAndIsolation(unittest.TestCase):
    @unittest.skipUnless(probe.BASE.is_file(), "score archive has not been written yet")
    def test_archived_rollups_and_role_accounting(self):
        frozen = probe.LOCK.read_bytes()
        lock = json.loads(frozen)
        archive = json.loads(probe.BASE.read_bytes())
        self.assertEqual(archive["freeze_sha256"], probe.digest(frozen))
        self.assertEqual(archive["engine"], lock["baseline"])
        overall = archive["overall"]
        self.assertEqual(overall["turns"], lock["dialogues"])
        role = overall["role"]
        self.assertEqual(role["gold"] - role["tp"], sum(overall["missed_roles"].values()))
        self.assertEqual(overall["wrong"], overall["history"]["pred"] - overall["history"]["tp"])
        self.assertTrue(overall["strict"] <= overall["complete"] <= overall["predicate"]["tp"])
        self.assertEqual(overall["anchored"] + overall["empty"]["gold"], overall["predicate"]["gold"])
        for field in ("tp", "pred", "gold"):
            self.assertEqual(sum(item[field] for item in overall["by_role"].values()), role[field])
            self.assertEqual(sum(item[field] for item in overall["empty_by_pool"].values()),
                             overall["empty"][field])
        for group in ("domains", "conditions"):
            rows = list(archive[group].values())
            for key in ("turns", "turn_exact", "complete", "strict", "wrong", "false_alarm", "rejected"):
                self.assertEqual(sum(item[key] for item in rows), overall[key])
            for key in ("role", "candidate", "predicate", "oracle", "history", "empty"):
                for field in ("tp", "pred", "gold"):
                    self.assertEqual(sum(item[key][field] for item in rows), overall[key][field])

    def test_delivery_and_labels_not_in_input(self):
        blob = probe.CASES.read_bytes()
        rows = probe.read_cases(blob)
        self.assertEqual(len(rows), 72)
        for request in probe.inputs(rows):
            self.assertEqual(set(request), {"turns"})
            self.assertTrue(all(set(t) == {"speaker", "text"} for t in request["turns"]))
        if probe.LOCK.exists():
            probe.verify(blob, json.loads(probe.LOCK.read_bytes()))

    def test_manifest_and_byte_drift(self):
        blob = probe.CASES.read_bytes()
        lock = probe.manifest(blob, probe.read_cases(blob), {}, "unit")
        probe.verify(blob, lock)
        for key in ("inputs_sha256", "cases_sha256", "protocol_sha256", "scorer_sha256", "protocol"):
            with self.assertRaises(ValueError):
                probe.verify(blob, dict(lock, **{key: "changed"}))
        with self.assertRaises(ValueError):
            probe.verify(blob.rstrip(b"\n") + b" \n", lock)

    def test_group_or_text_duplication(self):
        rows = probe.read_cases(probe.CASES.read_bytes())
        mixed = deepcopy(rows)
        mixed[0]["domain"] = "qa" if mixed[0]["domain"] != "qa" else "daily"
        for duplicate in (rows[:-1], rows + [deepcopy(rows[0])], mixed):
            with self.assertRaises(ValueError):
                probe.read_cases(b"\n".join(map(probe.canonical, duplicate)))

    def test_runtime_inputs_and_optional_segment_model_are_fingerprinted(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in probe.REFERENCE_FILES:
                file = root / name
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"x")
            base = probe.fingerprint(root)
            self.assertEqual(base["weight_bytes"], len(probe.MODEL_FILES))
            for name in (probe.LEXICON, "s90_lanes/predicate/data/synthetic_dialogues.py"):
                (root / name).write_bytes(b"changed")
                self.assertNotEqual(base["files_sha256"], probe.fingerprint(root)["files_sha256"])
                (root / name).write_bytes(b"x")
            (root / probe.SEGMENT_CODE).write_bytes(b"y")
            code = probe.fingerprint(root)
            self.assertNotEqual(base["files_sha256"], code["files_sha256"])
            self.assertEqual(base["weight_bytes"], code["weight_bytes"])
            (root / probe.SEGMENT_MODEL).write_bytes(b"{}")
            candidate = probe.fingerprint(root)
            self.assertNotEqual(code["files_sha256"], candidate["files_sha256"])
            self.assertEqual(candidate["weight_bytes"], base["weight_bytes"] + 2)

    def test_fingerprint_mismatch_stops_before_inference(self):
        with patch.object(probe.subprocess, "run") as run:
            with self.assertRaises(ValueError):
                probe.evaluate([], {"baseline": {}}, "", probe.ROOT)
            run.assert_not_called()

    def test_preflight_and_cold_exclusion(self):
        compile(probe.WORKER, "<child>", "exec")
        summary = probe.timings([sample()] * 4, [(90, 90), (2, 1), (1, 2), (3, 4)])["all"]
        self.assertEqual((summary["n"], summary["cpu_p50_ms"], summary["wall_p95_ms"]), (3, 2, 4))


def link_audit(rows, outputs):
    """Count slot errors independently, using returned triples rather than decoded frames."""
    totals = {"role": Counter(), "history": Counter(), "false_history": Counter()}
    for row, result in zip(rows, outputs, strict=True):
        turn = len(row["turns"]) - 1
        truth = {tuple(event["predicate"]) for event in row["events"]}
        offered = {tuple(x["predicate"]) for x in result["candidates"] if x["predicate"][0] == turn}
        selected = {tuple(x["predicate"]) for x in result["events"] if x["predicate"][0] == turn}
        gold = {(tuple(event["predicate"]), a["role"], tuple(a["span"]))
                for event in row["events"] for a in event["arguments"]}

        def triples(key):
            return {(tuple(x["predicate"]), x["role"], tuple(x["span"]))
                    for x in result[key] if x["predicate"][0] == turn}

        found, pool = triples("triples"), triples("argument_candidates")
        for link in gold:
            if link in found:
                outcome = "hit"
            elif link[0] not in offered:
                outcome = "no_proposal"
            elif link[0] not in selected:
                outcome = "not_selected"
            elif link not in pool:
                outcome = "no_link"
            else:
                outcome = "wrong_selection"
            for group in ("role", "history") if link[2][0] < turn else ("role",):
                totals[group][outcome] += 1
                totals[group]["in_pool"] += link in pool
                totals[group]["reachable"] += link in pool and link[0] in selected
        for link in found - gold:
            if link[2][0] == turn:
                continue
            if link[0] not in truth:
                outcome = "spurious_predicate"
            elif any(y[:2] == link[:2] for y in gold):
                outcome = "span_mismatch"
            else:
                outcome = "extra_slot"
            totals["false_history"][outcome] += 1
    return totals


@unittest.skipUnless(os.environ.get("S90_SELECTION12_AUDIT") == "1", "opt-in pinned engine replay")
class PinnedReference(unittest.TestCase):
    def test_antecedent_reachability(self):
        rows = probe.verify(probe.CASES.read_bytes(), json.loads(probe.LOCK.read_bytes()))
        base = json.loads(probe.BASE.read_bytes())
        with probe.reference_root() as engine:
            self.assertEqual(probe.fingerprint(engine), base["engine"])
            proc = subprocess.run(
                [sys.executable, "-B", "-c", probe.WORKER, ""], cwd=engine, capture_output=True,
                input=probe.canonical(probe.inputs(rows)), timeout=300, check=True,
                env=dict(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
                         OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                         PATH=os.defpath, LANG="C.UTF-8"))
        outputs = json.loads(proc.stdout)[0]
        counts = link_audit(rows, outputs)
        self.assertEqual(probe.score(rows, outputs)["prediction_sha256"], base["prediction_sha256"])
        overall = base["overall"]
        self.assertEqual(counts["role"], Counter(overall["missed_roles"], hit=overall["role"]["tp"],
                                               in_pool=overall["oracle"]["tp"], reachable=10))
        self.assertEqual(counts["history"], Counter(in_pool=2, reachable=2, no_proposal=4, not_selected=2,
                                                   no_link=4, wrong_selection=2))
        self.assertEqual(counts["false_history"], Counter(spurious_predicate=14, extra_slot=7, span_mismatch=11))


if __name__ == "__main__":
    unittest.main()
