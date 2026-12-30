"""Dev-only baseline comparison with the standard isolated evaluator."""
from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import compare_arms
from .dataset import read_rows


class ReviewedControls(TestCase):
    @classmethod
    def setUpClass(cls):
        from . import baselines
        cls.rows = read_rows("train")[:3]
        scratch = TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.folder = Path(scratch.name)
        cls.arms = baselines.measure(cls.rows, cls.folder)

    def test_explicit_group_uses_distinct_model_inputs(self):
        with patch("sys.argv", ["compare_arms", "--baselines", "new-output"]), \
                patch("s90_lanes.eval.baselines.run") as run:
            compare_arms.main()
        run.assert_called_once_with(Path("new-output"))

    def test_no_other_switch_can_relabel_the_controls(self):
        for args in (["--guard"], ["--predictor", "unknown"], ["--research"],
                     ["--split", "train"], ["--output", "fixed"], ["--transfer"],
                     ["--predictions-dir", "old"], ["--model-file", "other"]):
            with self.subTest(args=args), patch("sys.argv", ["compare_arms", "--baselines", "x", *args]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                compare_arms.main()
            self.assertEqual(exc.exception.code, 2)

    def test_smoke_counts_model_paths_and_declared_roles(self):
        from . import baselines
        arms = self.arms
        baselines.verify(self.rows, self.folder, arms)
        with self.subTest("frozen order and model inventory"):
            self.assertEqual([a["key"] for a in arms], ["s88_original", "local_s89_fit88",
                                                         "external_b", "s90-integrated", "local_s89_link87"])
            self.assertEqual([len(a["inference_inputs_sha256"]) for a in arms], [1, 2, 1, 1, 2])
            self.assertEqual([a["metrics"]["predictor_calls"] for a in arms], [3]*5)
            self.assertEqual(arms[2]["predictions_sha256"], arms[3]["predictions_sha256"])
            self.assertNotEqual(arms[1]["inference_inputs_sha256"], arms[4]["inference_inputs_sha256"])
            self.assertEqual(arms[0]["metrics"]["role_predicted"], 6)
            self.assertEqual(arms[1]["metrics"]["role_predicted"], 10)
            self.assertEqual(arms[4]["metrics"]["role_predicted"], 10)

    def test_recount_rejects_numeric_aliases_and_invalid_measurements(self):
        from . import baselines
        for field, wrong in (("role_hit", float(self.arms[0]["metrics"]["role_hit"])),
                             ("predictor_calls", 3.0), ("cpu_total_ms", -1), ("wall_ms_p50", False),
                             ("cpu_ms_p95", float("inf")), ("cpu_ms_p99", 0.00001),
                             ("peak_rss_bytes", True), ("model_bytes", float(self.arms[0]["metrics"]["model_bytes"]))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                arms = deepcopy(self.arms)
                arms[0]["metrics"][field] = wrong
                baselines.verify(self.rows, self.folder, arms)

    def test_ablation_cannot_be_reported_as_the_local_baseline(self):
        from . import baselines
        for field in ("predictor", "route", "inference_inputs_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                arms = deepcopy(self.arms)
                arms[1][field] = arms[-1][field]
                baselines.verify(self.rows, self.folder, arms)
        with self.assertRaises(ValueError):
            baselines.verify(self.rows, self.folder, self.arms[:-1])

    def test_no_partial_directory_on_missing_arm_or_existing_destination(self):
        from . import baselines
        with TemporaryDirectory() as td:
            dest = Path(td) / "run"
            with patch.object(baselines, "evaluate", return_value=dict(status="NOT_RUN", reason="fixture")):
                with self.assertRaisesRegex(ValueError, "NOT_RUN.*fixture"):
                    baselines.run(dest)
            self.assertEqual(list(Path(td).iterdir()), [])
            dest.mkdir()
            with self.assertRaises(FileExistsError):
                baselines.run(dest)
            self.assertEqual(list(dest.iterdir()), [])
