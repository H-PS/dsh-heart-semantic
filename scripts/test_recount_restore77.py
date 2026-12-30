"""Exercise both RESTORE77 scoring paths on constructed observations without decoding."""
from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from scripts import audit_restore77 as audit
from scripts import recount_restore77 as offline
from scripts.test_audit_restore77 import example, message


def invented_step(rows):
    visible = rows[-1]["speaker"] == "user" and not rows[-1].get("withdrawn")
    if not visible:
        return dict(view=None, full=audit.digest(None), cost=[1, 1, 0])
    window = audit.projection(rows)
    current = audit.digest(dict(speaker="user", text=rows[-1]["text"]))
    refs = [dict(id=r["id"], speaker=r["speaker"], version=r["version"]) if r else None for r in window]
    view = dict(core=audit.digest([]), current=current, sources=refs, links=[], decisions=[], arguments=[],
                life=[], personal_evidence=[], evidence=[], materials={arm: [] for arm in offline.MATERIAL},
                contexts={arm: dict(texts=[], sources=None if arm == "pas" else [], used=0, links=[])
                          for arm in offline.MATERIAL})
    return dict(view=view, full=audit.digest(view), cost=[1000, 1100, 1])


def invented_runs():
    records = {}
    for name, case in audit.cases().items():
        rows = case["rows"]
        live = [invented_step(rows[:i]) for i in range(1, len(rows)+1)]
        restored = [dict(deepcopy(step), checkpoint=[10, 20, 0], restore=[20, 30, 0], size=i)
                    for i, step in enumerate(live, 1)]
        probes = {probe: dict(status="rejected", calls=0, changed=False) for probe in audit.PROBES}
        records[name] = dict(live=live, restored=restored, cold=[deepcopy(live[-1])],
                             replay=deepcopy(live[-1]), rejections=probes)
    return records


def invented_record():
    runs = invented_runs()
    files = dict.fromkeys(offline.RUNTIME, offline.digest(None))
    files.update({f: sha256((offline.ROOT / f).read_bytes()).hexdigest() for f in offline.SCORERS})
    header = dict(inputs=files, pins=audit.PINS, python="test", generated=0, peak_kib=1, digest=audit.digest(runs))
    return dict(header, runs=runs, result=audit.recount(runs), header_digest=audit.digest(header))


def with_evidence():
    rows = example()["rows"]
    rows.append(message("next", 1, "我再读一遍。", reply_to=["end", 1]))
    step = invented_step(rows)
    view = step["view"]
    refs = view["sources"]
    predicate, actor = [3, 2, 3], [2, 0, 1]
    view.update(decisions=[[predicate, True, []]], arguments=[[["actor", actor]]],
                life=[predicate], personal_evidence=[predicate],
                evidence=[dict(source=refs[3], dependencies=refs[1:3], arguments=[["actor", actor, refs[2]]])])
    view["materials"]["shadow"] = [1]
    view["contexts"]["shadow"] = dict(
        sources=[refs[1]], texts=[audit.digest(rows[2]["text"])], used=7,
        links=[dict(basis="same_event", earlier=[1, 3, 4], now=predicate)])
    return rows, step


class Recount(TestCase):
    def test_revisions_hide_dependents_but_leave_peers_as_holes(self):
        rows = example()["rows"]
        rows.insert(1, message("obsolete", 1, "没时间。", reply_to=["book", 1]))
        window, deps = offline.project(rows)
        self.assertEqual(window, [None, *rows[-2:]])
        self.assertEqual(deps[-1], {3})
        self.assertEqual(offline.text_at(window, [1, 3, 4]), "读")
        for span in ([1, 1, 2], [1, 1, 3], [0, 0, 1], [1, 5, 9], [True, 3, 4]):
            with self.assertRaises(ValueError):
                offline.text_at(window, span)
        rows[3]["allow_context"] = False
        self.assertEqual(offline.project(rows)[0], [None]*3)
        with self.assertRaises(ValueError):
            offline.project(rows[1:])

    def test_detect_stale_material_and_witnesses(self):
        rows, original = with_evidence()
        offline.inspect_step(rows, original)
        for mutate in (
            lambda v: v.update(current=audit.digest({"speaker": "peer", "text": rows[-1]["text"]})),
            lambda v: v["sources"][1].update(version=1),
            lambda v: v["evidence"][0]["dependencies"].pop(0),
            lambda v: v["evidence"][0]["arguments"][0].__setitem__(2, v["sources"][1]),
            lambda v: v["arguments"][0][0].__setitem__(0, "theme"),
            lambda v: v["contexts"]["shadow"].update(used=6),
            lambda v: v["contexts"]["shadow"]["links"][0].update(earlier=[1, 2, 3]),
            lambda v: v["contexts"]["shadow"].update(sources=[v["sources"][3]]),
            lambda v: v["contexts"]["shadow"].update(texts=[audit.digest(rows[0]["text"])]),
            lambda v: v["decisions"][0][2].append("outside_life"),
        ):
            step = deepcopy(original)
            mutate(step["view"])
            with self.assertRaises(ValueError):
                offline.inspect_step(rows, step)

    def test_independent_flags_with_supplementary_codepoint(self):
        case = example()
        step = invented_step(case["rows"])
        view = step["view"]
        view.update(decisions=[[[1, 3, 4], True, ["outside_life", "restricted_span"]]],
                    links=[dict(content=[1, 0, 6], origin=None, reason="continuity_unknown")])
        wanted = {k for k, v in audit.target(case, step).items() if v}
        self.assertEqual(offline.flags(case["rows"], case["target"], case["word"], view), wanted)
        self.assertEqual(wanted, {"visible", "selected", "eligible", "covered", "unknown", "vetoed"})

    def test_all_controls_both_recounts_and_header(self):
        record = invented_record()
        audit.verify(record)
        result = record["result"]
        self.assertEqual(result["malformed"], 180)
        self.assertEqual(result["timing"]["cycle"]["calls"], 93)
        self.assertEqual(result["bytes"], [1, 50])
        self.assertEqual(result["counts"]["restricted"]["restored"]["invisible"], ["permission/restricted"])
        self.assertEqual(result["counts"]["allowed"]["live"]["selected"], [])
        for mutate in (
            lambda d: d.update(peak_kib=0),
            lambda d: d["runs"]["replacement/allowed"]["live"].pop(),
            lambda d: d["result"]["counts"]["restricted"]["restored"]["invisible"].clear(),
            lambda d: d["result"]["timing"]["cycle"].update(calls=0),
        ):
            changed = deepcopy(record)
            mutate(changed)
            with self.assertRaises(ValueError):
                offline.verify(changed)

    def test_step_and_probe_failures_kept_by_name(self):
        runs = invented_runs()
        key = "third/allowed"
        run = runs[key]
        run["restored"][0]["full"] = audit.digest(["different"])
        run["replay"]["view"]["core"] = audit.digest(["changed"])
        run["rejections"]["scope"].update(status="accepted")
        run["rejections"]["subject"].update(calls=1)
        run["rejections"]["owner"].update(changed=True)
        result = offline.recount(runs)
        self.assertEqual(result, audit.recount(runs))
        self.assertEqual(result["differences"], {key: [1, "replay"]})
        self.assertEqual(result["failures"][key].keys(), {"scope", "subject", "owner"})

    def test_control_and_checkpoint_must_not_decode(self):
        runs = invented_runs()
        run = runs["withdraw-after/allowed"]
        run["restored"][2]["cost"][-1] = 1
        for fn in (audit.recount, offline.recount):
            with self.assertRaises(ValueError):
                fn(runs)
        run["restored"][2]["cost"][-1] = 0
        run["restored"][0]["restore"][-1] = 1
        for fn in (audit.recount, offline.recount):
            with self.assertRaises(ValueError):
                fn(runs)

    def test_nearest_rank(self):
        costs = [[i*10**6, i*10**6, 0] for i in range(1, 21)]
        self.assertEqual(offline.stats(costs)["cpu_ms"], [10, 19, 20])
        self.assertEqual(offline.stats(costs), audit.latency(costs))
