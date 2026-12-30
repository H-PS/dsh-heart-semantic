"""Original synthetic risk cases and aggregate archive checks. No predictor calls."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import audit_s90 as audit
from s90_integrated.decoder import RouteUnavailable
from s90_lanes.eval import compare_arms, worker
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import DATA

V2 = audit.ROOT / "reports/s90-final/v2"


def _event(start, **extras):
    base = dict(predicate=[0, start, start + 1], source="speaker", factuality="asserted",
                status="asserted", roles={}, memory_eligible=True,
                negated=False, hypothetical=False, quoted=False)
    base.update(extras)
    return base


class AttributionTests(unittest.TestCase):
    def setUp(self):
        self.gold = [
            _event(3, roles={"actor": [0, 2, 3]}),
            _event(7, memory_eligible=False, negated=True, source="reported", quoted=True,
                   source_span=[0, 0, 2], source_text="🐦", factuality="not_asserted", status="not_asserted"),
            _event(10, memory_eligible=False, factuality="unknown", status="unknown"),
        ]
        self.rows = [dict(id="fixture", turns=[dict(speaker="A", text="🐦我跑，没说走，小王来"),
                                               dict(speaker="B", text="后来呢")],
                          gold=dict(events=self.gold))]
        self.guesses = deepcopy(self.gold)
        self.outputs = {"fixture": {"events": self.guesses}}

    def check(self):
        return audit.attribution(self.rows, self.outputs, score_all(self.rows, self.outputs))

    def test_exact_and_strict(self):
        result = self.check()
        self.assertEqual(result["permit_precision"], 1)
        self.assertEqual(result["permit_recall"], 1)
        self.assertEqual(result["strict_permit_precision"], 1)
        self.assertEqual(result["source_span_precision"], 1)
        self.assertEqual(result["source"]["spans_exact"], 1)
        self.assertEqual(result["risk"]["any"]["exact_attribution"], 1)
        self.guesses[0]["roles"]["theme"] = [0, 5, 6]
        self.assertEqual(self.check()["strict_permit_precision"], 0)
        self.guesses[0] = deepcopy(self.gold[0])
        self.guesses[0].pop("quoted")
        self.assertEqual(self.check()["strict_permit_precision"], 0)

    def test_nonoverlapping_permit_partition_and_risk_union(self):
        for guess in self.guesses:
            guess["memory_eligible"] = True
        self.guesses.append(_event(8))
        result = self.check()
        memory = result["memory"]
        self.assertEqual(result["permit_precision"], .25)
        self.assertEqual(memory["permits"], 4)
        self.assertEqual(memory["eligible"], 1)
        self.assertEqual(memory["denied"], 2)
        self.assertEqual(memory["unaligned"], 1)
        self.assertEqual(memory["risk_denied_gold"], 1)
        self.assertEqual(memory["risk_denied"], 1)
        self.assertEqual(memory["self_conflict"], 2)
        self.assertEqual(result["risk"]["any"]["permits"], 1)
        self.assertEqual(result["risk"]["any"]["exact_attribution"], 0)
        self.assertEqual(result["risk"]["negated"], result["risk"]["quoted"])
        self.guesses[1]["factuality"] = "asserted"
        self.assertEqual(self.check()["risk"]["any"]["false_assertions"], 1)

    def test_missing_fields_and_empty_denominators(self):
        self.guesses[0].pop("memory_eligible")
        self.guesses.pop(1)
        result = self.check()
        self.assertIsNone(result["permit_precision"])
        self.assertEqual(result["permit_recall"], 0)
        self.assertEqual(result["memory"]["present"], 1)
        self.assertEqual(result["source"]["spans_missing"], 1)
        self.assertIsNone(result["source_span_precision"])
        self.assertEqual(result["risk"]["any"]["gold"], 1)
        self.assertEqual(result["risk"]["any"]["aligned"], 0)
        self.gold.clear()
        self.assertIsNone(self.check()["permit_recall"])
        self.guesses.clear()
        self.assertEqual(self.check()["memory"]["selected"], 0)

    def test_wrong_anchor_and_extra_anchor(self):
        self.guesses[1]["source_span"] = [0, 2, 3]
        self.guesses.append(_event(8, source_span=[0, 0, 2]))
        result = self.check()
        source = result["source"]
        self.assertEqual(source["spans_predicted"], 2)
        self.assertEqual(source["spans_extra"], 1)
        self.assertEqual(source["spans_wrong"], 1)
        self.assertEqual(source["spans_missing"], 0)
        self.assertEqual(result["source_span_precision"], 0)
        self.guesses[1]["source_span"] = [0, 0, 2]
        self.gold[1]["source_text"] = "🐟"
        with self.assertRaisesRegex(ValueError, "denominator"):
            self.check()

    def test_unaligned_source_geometry_and_future_bindings(self):
        self.guesses.append(_event(8, source_span=[0, 1, 2]))
        with self.assertRaisesRegex(ValueError, "surrogate"):
            self.check()
        self.guesses[-1]["source_span"] = [1, 1, 2]
        with self.assertRaisesRegex(ValueError, "future source"):
            self.check()
        self.guesses[-1]["source_span"] = None
        self.guesses[-1]["roles"]["actor"] = [1, 1, 2]
        with self.assertRaisesRegex(ValueError, "future argument"):
            self.check()
        self.guesses.pop()
        self.outputs["fixture"]["argument_candidates"] = [
            dict(predicate=[0, 3, 4], role="actor", span=[1, 0, 1])]
        with self.assertRaisesRegex(ValueError, "future candidate"):
            self.check()

    def test_non_boolean_and_inconsistent_denominator(self):
        metrics = score_all(self.rows, self.outputs)
        with self.assertRaisesRegex(ValueError, "denominator"):
            audit.attribution(self.rows, self.outputs, dict(metrics, source_span_accuracy=None))
        for key in ("memory_eligible", "negated", "quoted", "hypothetical"):
            self.guesses[0] = _event(3, **{key: 1})
            with self.assertRaisesRegex(ValueError, "non-boolean"):
                self.check()


class InferenceInputsTests(unittest.TestCase):
    def test_unranked_dialogue_invalidates_whole_run(self):
        output = dict(events=[], diagnostics=dict(selected="candidate", errors={},
                                                   predicate_decoder="rank:competition", segment_decoder="rank:segment-empty",
                                                   role_decoder="rank:role-v3"))
        old = dict(events=[], diagnostics=dict(selected="candidate", errors={},
                                               role_decoder="joint"))
        turns = [dict(speaker="A", text="散步")]
        for failed in (old, dict(output, diagnostics=dict(output["diagnostics"], segment_decoder=None)),
                       dict(output, diagnostics=dict(output['diagnostics'], predicate_decoder='fusion'))):
            with patch.object(worker, "decode_dialogue", side_effect=[output, failed]):
                with self.assertRaisesRegex(RouteUnavailable, "degraded"):
                    worker.measure([turns, turns], route="s90-engine")

    def test_changed_during_run_and_missing_input(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(compare_arms, "LANES", Path(folder) / "lanes"):
            weight = Path(folder) / "weight.json"
            weight.write_bytes(b"{}")

            def replace(*args, **kwargs):
                weight.write_bytes(b"[]")
                return dict(status="RUN")

            with patch.object(compare_arms, "evaluate", side_effect=replace):
                with self.assertRaisesRegex(ValueError, "changed inference"):
                    compare_arms._measure([], "fixture", "fixture", inputs=[weight])
            weight.unlink()
            missing = dict(status="NOT_RUN", reason="missing model")
            with patch.object(compare_arms, "evaluate", return_value=missing):
                self.assertEqual(compare_arms._measure([], "fixture", "fixture", inputs=[weight]), missing)

    def test_runtime_fitting_data_bound_for_both_research_arms(self):
        for name in ("research-d", "research-e"):
            with patch.object(compare_arms, "evaluate", return_value=dict(arm=name, status="RUN")):
                arm = compare_arms._measure([], name, "fixture", inputs=compare_arms.RESEARCH_INPUTS)
            self.assertEqual(audit.verify_inputs(arm, {"disk_files": {}}, "new"),
                             arm["inference_inputs_sha256"])
            arm["inference_inputs_sha256"].clear()
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                audit.verify_inputs(arm, {"disk_files": {}}, "new")


class ResourceTests(unittest.TestCase):
    def setUp(self):
        meta = json.loads((V2 / "holdout.json").read_bytes())
        self.metrics = {a["arm"]: a["metrics"] for a in meta["arms"]}
        self.label = "S90-engine"
        self.engine = self.metrics[self.label]
        self.sha = audit.digest(V2 / "holdout.json")

    def test_disk_inventory_and_runtime_pickle(self):
        legacy = audit.resources(self.label, self.engine, self.sha)
        self.assertEqual(len(legacy["disk_files"]), 1)
        with tempfile.TemporaryDirectory() as folder, patch.object(audit, "ROOT", Path(folder)):
            lane = audit.ROOT / "s90_lanes"
            (lane / "argument").mkdir(parents=True)
            (lane / "argument/weights.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "missing model"):
                audit.resources(self.label, self.engine, "new")
            (lane / "role_rank.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "missing model"):
                audit.resources(self.label, self.engine, "new")
            (lane / "competition.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "missing model"):
                audit.resources(self.label, self.engine, "new")
            (lane / "segments.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "model size"):
                audit.resources(self.label, dict(self.engine, model_bytes=2), "new")
            current = audit.resources(self.label, dict(self.engine, model_bytes=8), "new")
        self.assertEqual(len(current["disk_files"]), 4)
        self.assertEqual(current["runtime_fit_pickle_bytes"], legacy["runtime_fit_pickle_bytes"])
        research = dict(self.metrics["research-e"], runtime_fit_pickle_bytes=None)
        with self.assertRaisesRegex(ValueError, "byte count"):
            audit.resources("research-e", research, self.sha)

    def test_invalid_timings_and_sizes(self):
        for key, value in [("cpu_total_ms", -1), ("cpu_ms_per_turn", 99),
                           ("wall_ms_p99", float("inf")), ("cpu_ms_p95", .1),
                           ("cold_first_call_ms", 1e8), ("dialogues_per_wall_second", 1),
                           ("model_bytes", None), ("runtime_fit_pickle_bytes", False),
                           ("peak_rss_bytes", 0), ("wall_ms_per_turn", float("nan")),
                           ("predictor_calls", 120.0)]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                audit.resources(self.label, dict(self.engine, **{key: value}), self.sha)
        self.engine["cpu_by_length"]["2-4"]["p95_ms"] = .001
        with self.assertRaisesRegex(ValueError, "percentiles"):
            audit.resources(self.label, self.engine, self.sha)

    def test_same_size_replaced_after_run(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(audit, "ROOT", Path(folder)):
            lane = audit.ROOT / "s90_lanes"
            (lane / "argument").mkdir(parents=True)
            (lane / "predicate/data").mkdir(parents=True)
            paths = [lane / "argument/weights.json", lane / "role_rank.json", lane / "competition.json",
                     lane / "segments.json", lane / "predicate/data/synthetic_dialogues.py"]
            for path in paths:
                path.write_bytes(b"{}")
            with patch.object(compare_arms, "LANES", lane):
                arm = dict(arm=self.label, inference_inputs_sha256=compare_arms._inventory(paths))
            metrics = dict(self.engine, model_bytes=8)
            measured = audit.resources(self.label, metrics, "new")
            self.assertEqual(audit.verify_inputs(arm, measured, "new"), arm["inference_inputs_sha256"])
            for path in paths:
                path.write_bytes(b"[]")
                measured = audit.resources(self.label, metrics, "new")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    audit.verify_inputs(arm, measured, "new")
                path.write_bytes(b"{}")

    def test_v2_matches_archived_aggregate(self):
        result = audit.audit(V2)
        self.assertFalse(result["performance_replayed"])
        self.assertTrue(result["measurements_checked"])
        self.assertEqual(result["report_sha256"], self.sha)
        self.assertEqual(len(result["arms"]), 8)
        verified = [a for a in result["arms"] if a["status"] == "VERIFIED"]
        self.assertEqual(len(verified), 5)
        for arm in verified:
            self.assertEqual(arm["resources"]["calls"], 120)
            self.assertEqual(arm["source"]["spans_gold"], 20)
            self.assertEqual(arm["memory"]["gold"], 492)
        engine = next(a for a in verified if a["arm"] == self.label)
        keys = ("permits", "eligible", "denied", "risk_denied", "unaligned")
        self.assertEqual([engine["memory"][k] for k in keys], [58, 11, 10, 1, 37])
        b = next(a for a in verified if a["arm"] == "S89-B")
        self.assertEqual(b["memory"]["present"], 0)
        self.assertIsNone(b["permit_precision"])

    def test_atomic_publication_and_destination(self):
        with self.assertRaisesRegex(ValueError, "evaluation data"):
            audit.publish(DATA, {})
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            target = folder / "audit.json"
            audit.publish(folder, {"count": 2})
            with self.assertRaises(ValueError):
                audit.publish(folder, {"count": float("nan")})
            self.assertEqual(json.loads(target.read_bytes()), {"count": 2})
            self.assertEqual(list(folder.iterdir()), [target])
            target.unlink()
            target.symlink_to(folder / "absent")
            with self.assertRaisesRegex(ValueError, "destination"):
                audit.publish(folder, {})


if __name__ == "__main__":
    unittest.main()
