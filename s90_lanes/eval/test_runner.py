import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from s90_integrated.decoder import RouteUnavailable

from .dataset import DATA, read_rows
from .recompute import read_predictions, replay
from .run import DECODER, MODEL_B, check_destination, evaluate, infer, markdown, protocol, publish
from .worker import measure, project


class RunnerTests(unittest.TestCase):
    def test_engine_is_not_silently_replaced(self):
        turns = read_rows("dev")[0]["turns"]
        with patch("s90_lanes.joint.api.decode", side_effect=RuntimeError()):
            with self.assertRaisesRegex(RouteUnavailable, "degraded"):
                measure([turns], DECODER, "s90-engine")
        response = measure([turns], DECODER, "s90-engine")
        self.assertGreater(response["performance"]["runtime_fit_pickle_bytes"], 0)

    def test_only_turns_go_to_predictor(self):
        rows = read_rows("dev")[:2]
        with patch("s90_lanes.eval.run.subprocess.run") as process:
            process.return_value.returncode = 0
            process.return_value.stdout = '{"status":"NOT_RUN"}'
            infer(rows, DECODER)
            request = json.loads(process.call_args.kwargs["input"])
            self.assertEqual(request["dialogues"], [row["turns"] for row in rows])
            self.assertEqual(set(request), {"dialogues", "predictor", "route"})
        self.assertEqual(project({"events": [], "diagnostics": {"ignored": True}}), {"events": []})

    def test_bad_predictor_does_not_score(self):
        rows = read_rows("dev")[:1]
        unavailable = evaluate(rows, "absent", "nonexistent_s90_lane:predict")
        self.assertEqual(unavailable["status"], "NOT_RUN")
        self.assertFalse(unavailable["metrics"])
        with self.assertRaisesRegex(TypeError, "dialogue result"):
            measure([rows[0]["turns"]], "s90_integrated.schema:validate_turns")
        with self.assertRaises(ValueError):
            check_destination(DATA / "HOLDOUT" / "rows.jsonl")

    def test_inference_files_and_replay(self):
        rows = read_rows("dev")
        with tempfile.TemporaryDirectory(dir=DATA.parent) as directory:
            root = Path(directory)
            predictions = root / "predictions.jsonl"
            arm = evaluate(rows, "S89-B", DECODER, route="external_b", predictions=predictions)
            self.assertEqual(arm["status"], "RUN")
            metrics = arm["metrics"]
            self.assertEqual(metrics["predictor_calls"], 80)
            self.assertEqual(metrics["model_bytes"], MODEL_B.stat().st_size)
            self.assertGreater(metrics["peak_rss_bytes"], 0)
            self.assertGreater(metrics["cpu_total_ms"], 0)
            self.assertGreaterEqual(metrics["cpu_ms_p95"], metrics["cpu_ms_p50"])
            self.assertAlmostEqual(metrics["cpu_ms_per_turn"], metrics["cpu_total_ms"] / 210, places=5)
            report = dict(protocol=protocol("dev", rows), arms=[arm])
            with patch("builtins.print"):
                publish(report, root / "result")
            self.assertEqual((root / "result.md").read_text(), markdown(report))
            recomputed = replay("dev", predictions, root / "result.json")
            self.assertEqual(recomputed["matched_arms"], ["S89-B"])
            self.assertEqual(recomputed["metrics"]["role_f1"], metrics["role_f1"])
            history = recomputed["diagnostics"]["history"]
            self.assertEqual(history["exact"], metrics["historical_role_hit"])
            self.assertEqual(sum(history.values()), metrics["historical_role_predicted"])
            pool = recomputed["diagnostics"]["argument_pool"]
            self.assertEqual(metrics["argument_oracle_hit"] - pool["in_pool_missed"] + pool["correct_outside_pool"],
                             metrics["role_hit"])
            metrics["role_f1"] = -1
            with patch("builtins.print"):
                publish(report, root / "result")
            with self.assertRaisesRegex(ValueError, "report mismatch"):
                replay("dev", predictions, root / "result.json")
            with predictions.open("a") as stream:
                print(json.dumps({"id": rows[0]["id"], "result": {}}), file=stream)
            with self.assertRaisesRegex(ValueError, "duplicate prediction"):
                read_predictions(predictions)
