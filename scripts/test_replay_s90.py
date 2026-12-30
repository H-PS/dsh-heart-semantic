"""Integration and tamper checks against private temporary copies of v1 outputs."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from s90_lanes.eval.dataset import DATA
from s90_lanes.eval import compare_arms, worker
from s90_lanes.eval.run import digest
from scripts import replay_s90 as audit

V1 = Path(__file__).resolve().parents[1] / "reports/s90-final/v1"


class GuardReplayTests(unittest.TestCase):
    def test_paired_inventory_is_pinned_independently_of_report(self):
        models = compare_arms.ENGINE_WEIGHTS
        inputs = compare_arms.ENGINE_INPUTS
        arms = {}
        for label in ("S90-engine", audit.GUARD):
            extra = (compare_arms.GUARD_MODEL,) if label == audit.GUARD else ()
            arms[label] = dict(inference_inputs_sha256=compare_arms._inventory(inputs + extra),
                               metrics=dict(model_bytes=sum(path.stat().st_size for path in models + extra)))
        audit._check_guard_pair(arms)
        for arm in arms.values():
            arm["metrics"]["model_bytes"] -= 1
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit._check_guard_pair(arms)
        for arm in arms.values():
            arm["metrics"]["model_bytes"] += 1
        guard = arms[audit.GUARD]["inference_inputs_sha256"]
        with patch.dict(guard, {audit.GUARD_FILE: "0" * 64}):
            with self.assertRaisesRegex(ValueError, "inventory"):
                audit._check_guard_pair(arms)
        for arm in arms.values():
            del arm["inference_inputs_sha256"]["s90_lanes/role_rank.json"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit._check_guard_pair(arms)

    def test_worker_rejects_missing_guard_and_mixed_routes(self):
        turns = [{"speaker": "user", "text": "我找到了铅笔。"}]
        for route in ("s90-engine", "s90-engine-guard"):
            result = worker.decode_dialogue(turns, route=route)
            diagnostics = result["diagnostics"]
            changes = [{"route": "s90-integrated"}, {"stages": {}}, {"input_mutations": ["joint"]},
                       {"bio_guard": {"status": "RUN", "policy": "unknown"}}]
            with patch.object(worker, "resolve", return_value=lambda turns: result):
                for change in changes:
                    with self.subTest(route=route, change=change), patch.dict(diagnostics, change):
                        with self.assertRaises(worker.RouteUnavailable):
                            worker.measure([turns], route=route)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.report = self.root / "holdout.json"
        self.output = self.root / "replay.json"
        self.predictions = self.root / "predictions"
        shutil.copyfile(V1 / "holdout.json", self.report)
        shutil.copytree(V1 / "predictions", self.predictions)
        self.recorded = json.loads(self.report.read_text(encoding="utf-8"))
        self.arms = {arm["arm"]: arm for arm in self.recorded["arms"]}

    def assert_rejected(self, message):
        self.report.write_text(json.dumps(self.recorded), encoding="utf-8")
        self.output.write_text("previous audit", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, message):
            audit.publish(self.root)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous audit")

    def test_exact_replay_and_empty_group(self):
        self.assertEqual(audit.publish(self.root), {"NOT_RUN": 3, "VERIFIED": 5})
        summary = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertFalse(summary["performance_replayed"])
        self.assertEqual(summary["report_sha256"], digest(self.report))
        for arm in summary["arms"]:
            if arm["status"] == "NOT_RUN":
                self.assertEqual(set(arm), {"arm", "status"})
                continue
            bands = arm["by_length"]
            self.assertEqual(bands["5-19"], {"samples": 0, "metrics": None})
            for key in ("samples", "role_gold", "role_hit", "historical_role_hit"):
                self.assertEqual(sum(b["metrics"][key] for b in bands.values() if b["samples"]),
                                 arm["metrics"][key])
            counts = arm["diagnostics"]
            for bucket, field in (("history", "historical_role_predicted"),
                                  ("history_gold", "historical_role_gold"),
                                  ("factuality", "predicate_gold")):
                self.assertEqual(sum(counts[bucket].values()), arm["metrics"][field])
        original = digest(self.output)
        audit.publish(self.root)
        self.assertEqual(digest(self.output), original)

    def test_frozen_inputs_and_scorer(self):
        with patch.object(audit, "SCORER_SHA256", "0" * 64):
            self.assert_rejected("scorer SHA")
        self.recorded["protocol"]["split_sha256"] = "0" * 64
        self.assert_rejected("protocol mismatch")

    def test_duplicate_arm_and_wrong_decoder(self):
        self.recorded["arms"].append(self.arms["S87"])
        self.assert_rejected("duplicate")
        self.recorded["arms"].pop()
        self.arms["S89-B"]["route"] = "s90-integrated"
        self.assert_rejected("identity")

    def test_invalid_not_run(self):
        self.arms["S87"]["metrics"] = {"role_f1": 0}
        self.assert_rejected("invalid NOT_RUN")
        self.arms["S87"]["metrics"] = {}
        self.arms["S89-B"].update(status="NOT_RUN", reason="missing", metrics={})
        self.arms["S89-B"].pop("predictions_sha256")
        (self.predictions / "external_b.jsonl").unlink()
        self.assert_rejected("invalid NOT_RUN")

    def test_wrong_hash_missing_file_or_unreported_file(self):
        target = self.predictions / "external_b.jsonl"
        with target.open("ab") as stream:
            stream.write(b"\n")
        self.assert_rejected("prediction file or SHA")
        target.unlink()
        self.assert_rejected("inventory")
        target.touch()
        (self.predictions / "s87.jsonl").touch()
        self.assert_rejected("inventory")

    def test_rehash_cannot_hide_incomplete_predictions(self):
        target = self.predictions / "external_b.jsonl"
        target.write_bytes(b"")
        self.arms["S89-B"]["predictions_sha256"] = digest(target)
        self.assert_rejected("result ids")

    def test_report_metric_and_call_counts(self):
        metrics = self.arms["S89-B"]["metrics"]
        metrics["predictor_calls"] -= 1
        self.assert_rejected("call count")
        metrics["predictor_calls"] += 1
        metrics["role_f1"] = -1
        self.assert_rejected("report mismatch")

    def test_output_cannot_target_data_or_follow_link(self):
        with self.assertRaisesRegex(ValueError, "evaluation data"):
            audit.publish(DATA)
        before = digest(self.report)
        self.output.symlink_to(self.report)
        with self.assertRaisesRegex(ValueError, "destination"):
            audit.publish(self.root)
        self.assertEqual(digest(self.report), before)

    def test_length_cutoffs(self):
        rows = [{"turns": [None] * n} for n in (2, 4, 5, 19, 20, 50)]
        self.assertEqual(audit._bands(rows), {"2-4": rows[:2], "5-19": rows[2:4], "20+": rows[4:]})

    def test_facts_missing_and_history_denominators(self):
        events = [dict(predicate=[1, i, i + 1], factuality="asserted", roles={"actor": [0, 0, 1]})
                  for i in range(5)]
        outputs = {"fiction": {"events": [
            dict(predicate=[1, 0, 1], status="asserted", roles={"actor": [0, 0, 1]}),
            dict(predicate=[1, 1, 2], factuality="unknown", roles={"actor": [0, 1, 2]}),
            dict(predicate=[1, 2, 3], roles={"actor": [1, 0, 1]}),
            dict(predicate=[1, 3, 4], factuality=None, status="asserted"),
        ]}}
        rows = [{"id": "fiction", "gold": {"events": events}}]
        metrics = dict(predicate_gold=5, attribute_misses={"factuality": 4},
                       historical_role_gold=5, historical_role_hit=1, historical_role_predicted=2)
        diagnostics = {"history": {"exact": 1, "wrong_history_span": 1}}
        result = audit._errors(rows, outputs, metrics, diagnostics)
        self.assertEqual(result["factuality"], dict(missed_predicate=1, missing_field=2,
                                                    wrong_value=1, correct=1))
        self.assertEqual(result["history_gold"], dict(missed_predicate=1, missing_role=1,
                                                       local_only=1, wrong_history_span=1, exact=1))
        with self.assertRaisesRegex(ValueError, "denominator"):
            audit._errors(rows, outputs, dict(metrics, historical_role_gold=4), diagnostics)


if __name__ == "__main__":
    unittest.main()
