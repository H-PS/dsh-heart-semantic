"""Contract tests for the train/dev-only M0 observer."""
from unittest import TestCase

from baselines.s89_b.ranker import Ranker
from s90_lanes.eval.dataset import read_rows
from scripts.measure_m0 import DEFAULT_DEV_PREDICTIONS, measure


class M0MeasurementTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranker = Ranker.load()

    def test_smoke_buckets_and_trace(self):
        rows = read_rows("dev")[:4]
        report = measure("dev", rows, self.ranker, limit=4)
        self.assertEqual(sum(report["miss_buckets"].values()), report["fn"])
        self.assertEqual(report["unexplained_difference"], 0)
        self.assertFalse(report["stages"]["final_untraced"])
        self.assertEqual(len(report["traces"]), 4)

    def test_full_dev_fingerprint_and_four_buckets(self):
        report = measure("dev", read_rows("dev"), self.ranker, stored=DEFAULT_DEV_PREDICTIONS)
        self.assertTrue(report["fingerprint"]["unchanged"])
        self.assertEqual(report["fingerprint"]["stored_sha"],
                         "e3e2158252b1211ac7a76ef31626a46dfcceaebe1447d59b6c6a130f1061d72c")
        self.assertEqual(report["miss_buckets"],
                         {"no_candidate": 80, "not_selected": 169,
                          "no_argument": 90, "wrong_choice": 5})
        self.assertEqual(report["fn"], 344)
        self.assertEqual(report["outside_pool"]["by_role"], {"time": 11})
        self.assertEqual(report["outside_pool"]["correct_by_role"], {"time": 10})
        self.assertEqual(set(report["roles"]["schema_9"]),
                         {"actor", "theme", "experiencer", "time", "location", "instrument",
                          "cause", "result", "recipient"})
        self.assertEqual(report["score"]["argument_oracle_coverage"], .206818)
        self.assertEqual(report["coverage"]["compatibility_5"]["gold"], 365)
        self.assertEqual(report["coverage"]["schema_9"]["winning_with_fixed_hit"], 101)
        self.assertEqual(report["coverage"]["schema_9"]["any_path_hit"], 125)
        self.assertEqual(report["conditional"]["winning_event"]["gold"], 191)
        self.assertEqual(report["conditional"]["winning_event"]["final_hit"], 96)
        for trace in report["traces"]:
            for item in trace["final"]:
                predicate, role, span = item["triple"]
                slots, = [b for b in trace["branches"] if b["branch"] == item["branch"]
                          and b["predicate"] == predicate]
                self.assertTrue(slots["winner"] and slots["selected"])
                if item["origin"] == "fixed":
                    self.assertEqual(slots["fixed"][role], span)
                else:
                    self.assertIn(span, slots["source_filter"][role]["retained"])

    def test_losing_branch_cannot_explain_missing_fixed_generation(self):
        from copy import deepcopy
        from scripts.m0_trace import capture, observe_scene
        from scripts.measure_m0 import _normalise, project
        turns = read_rows("train")[0]["turns"]
        raw, pools, items = capture(turns, self.ranker)
        result = project(_normalise(turns, raw, pools))
        item = next(x for x in items if x["selected"] and x["fixed"])
        losing_copy = deepcopy(item)
        losing_copy.update(winner=False, selected=False)
        item["fixed"].clear()
        with self.assertRaisesRegex(ValueError, "exact winning generation"):
            observe_scene(turns, result, raw, items + [losing_copy])

    def test_mismatched_projection_pool_and_source_are_rejected(self):
        from copy import deepcopy
        from scripts.m0_trace import capture, observe_scene
        from scripts.measure_m0 import _normalise, project
        turns = read_rows("train")[0]["turns"]
        raw, pools, items = capture(turns, self.ranker)
        result = project(_normalise(turns, raw, pools))
        for key, message in (("triples", "projected roles"), ("argument_candidates", "winning option pool"),
                             ("candidates", "proposal projection")):
            changed = deepcopy(result)
            changed[key].clear()
            with self.assertRaisesRegex(ValueError, message):
                observe_scene(turns, changed, raw, items)
        gate = next(g for i in items for g in i["source_filter"].values() if g["retained"])
        gate["blocked"] = True
        with self.assertRaisesRegex(ValueError, "blocked source"):
            observe_scene(turns, result, raw, items)

    def test_utf16_and_recovered_hooks_on_bad_input(self):
        from baselines.s89_b import memory, engine
        from scripts.m0_trace import capture, observe_scene
        from scripts.measure_m0 import _normalise, project
        saved = memory.argument_options, engine.decode_path
        with self.assertRaises(KeyError):
            capture([{"text": "🙂"}], self.ranker)
        self.assertEqual(saved, (memory.argument_options, engine.decode_path))
        turns = [dict(speaker="test", text="🙂我昨天买了苹果。")]
        raw, pools, items = capture(turns, self.ranker)
        result = project(_normalise(turns, raw, pools))
        observe_scene(turns, result, raw, items)
        self.assertTrue(items)
        items[0]["source_span"] = (0, 0, 1)
        with self.assertRaisesRegex(ValueError, "surrogate pair"):
            observe_scene(turns, result, raw, items)

    def test_r58_summary_is_reproducible_without_overwriting_evidence(self):
        from contextlib import redirect_stdout
        from io import StringIO
        import json
        from scripts.measure_m0 import ROOT, main

        summary = json.loads((ROOT / "reports/s90-final/v3/M0-r58.json").read_bytes())
        self.assertFalse(any("--output" in command for command in summary["commands"]))
        self.assertIn("python3 -B -m unittest -q scripts.test_measure_m0", summary["commands"])
        output = StringIO()
        with redirect_stdout(output):
            main([])
        self.assertEqual(summary["archive_reference"],
                         "reports/s90-final/v3/M0-CANDIDATE-DIAGNOSTICS-v2.json")
        self.assertTrue(output.getvalue().encode() == (ROOT / summary["archive_reference"]).read_bytes(),
                        "train/dev traces or frozen bindings changed")
        full = json.loads(output.getvalue())
        fields = ("conditional", "coverage", "fingerprint", "fn", "generated_prediction_sha256",
                  "miss_buckets", "outside_pool", "samples", "score", "unexplained_difference")
        projected = {key: full[key] for key in ("generation_calls", "source_version", "inputs")}
        projected["splits"] = {s: {k: full[s][k] for k in fields} for s in ("train", "dev")}
        # JSON comparison distinguishes bools, integers and floats. Do not log raw digests.
        recorded = {key: summary[key] for key in projected}
        self.assertTrue(json.dumps(recorded, sort_keys=True) == json.dumps(projected, sort_keys=True),
                        "R58 projection differs from the rerun")
