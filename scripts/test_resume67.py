"""Recovery safeguards, using no holdout examples or real workers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import resume67 as r


class ResumeTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pred = self.root / "predictions"
        self.pred.mkdir()
        for route in r.SAVED:
            (self.pred / f"{route}.jsonl").touch()

    def test_no_second_launch_or_clobber(self):
        r.initial(self.root)
        for path in (self.root / "resume.json", self.root / "holdout.md",
                     self.pred / "research-d.jsonl", self.root / "replay.json"):
            with self.subTest(name=path.name):
                path.touch()
                with self.assertRaises(ValueError):
                    r.initial(self.root)
                path.unlink()
        next(self.pred.iterdir()).unlink()
        with self.assertRaises(ValueError):
            r.initial(self.root)

    def test_recovery_preserves_unknown_timings_and_rejects_drift(self):
        path = self.pred / "external_b.jsonl"
        path.write_text('{"id":"row","result":{"events":[]}}\n')
        reference = dict(arm="S89-B", route="external_b")
        rows = [dict(id="row", turns=[{}, {}])]
        with patch.object(r.run, "infer", side_effect=AssertionError), patch.object(
                r, "cross_check", return_value={"samples": 1}), patch.dict(
                r.SAVED, external_b=r.run.digest(path)):
            m = r.recover(rows, self.pred, reference)["metrics"]
            self.assertEqual(m["cpu_by_length"], {"2-4": {"calls": 1}})
            self.assertEqual(m["performance_status"], "NOT_RUN")
            self.assertNotIn("cpu_ms_p50", m)
            self.assertNotIn("peak_rss_bytes", m)
            with self.assertRaisesRegex(ValueError, "missing"):
                r.recover([], self.pred, reference)
            path.write_text("")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                r.recover(rows, self.pred, reference)

    def test_only_unsaved_workers_once(self):
        with patch.object(r.compare, "_measure", side_effect=lambda *a, **k: (a, k)):
            calls = list(r.remainder([], self.pred))
        expected = ["s90-engine-" + suffix for suffix in ("consensus", "slots", "transfer", "contrast", "modal")]
        expected.extend(("research-d", "research-e"))
        self.assertEqual([k["predictions"].stem for _, k in calls], expected)
        self.assertFalse(set(expected) & r.SAVED.keys())
        for args, kwargs in calls:
            self.assertEqual(kwargs["predictions"].parent, self.pred)
            self.assertEqual(kwargs.get("route", args[1]), kwargs["predictions"].stem)
