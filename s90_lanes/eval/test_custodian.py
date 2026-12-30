"""End-to-end contract checks with real reviewed adapters and synthetic rows."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import custodian
from .test_custodian_panel import bundle, fixtures


class CustodianTests(TestCase):
    @classmethod
    def setUpClass(cls):
        workspace = TemporaryDirectory()
        cls.addClassCleanup(workspace.cleanup)
        cls.root = Path(workspace.name)
        cls.panel, cls.out = cls.root / "panel", cls.root / "private"
        cls.panel.mkdir()
        cls.pin = bundle(cls.panel)
        cls.report = cls.out / "summary.json"
        with patch.dict(os.environ, custodian.THREADS):
            cls.summary_pin = custodian.run(cls.panel, cls.pin, cls.out)

    def test_only_four_reviewed_arms_equal_b_and_no_row_data_in_summary(self):
        raw = self.report.read_bytes()
        self.assertEqual(self.summary_pin, sha256(raw).hexdigest())
        doc = json.loads(raw)
        self.assertEqual(doc["purpose"], "contract_fixture")
        self.assertEqual(doc["independent_acceptance"], "NOT_RUN")
        self.assertEqual(doc["counts"]["history"], 1)
        self.assertEqual(doc["counts"]["empty"], 1)
        self.assertEqual(doc["manifest_sha256"], self.pin)
        self.assertEqual(doc["extra_generation_calls"], 0)
        arms = doc["arms"]
        self.assertEqual([a["key"] for a in arms], [
            "s88_original", "local_s89_fit88", "external_b", "s90-integrated"])
        self.assertEqual([a["metrics"]["predictor_calls"] for a in arms], [3]*4)
        self.assertEqual(arms[2]["predictions_sha256"], arms[3]["predictions_sha256"])
        self.assertEqual(len(list(self.out.iterdir())), 5)
        self.assertEqual(self.out.stat().st_mode & 0o077, 0)
        for row in fixtures():
            for value in (row["id"], row["family"], row["turns"][0]["text"]):
                self.assertNotIn(value, json.dumps(doc, ensure_ascii=False))

    def test_local_recount_without_predictor_and_failure_on_tampering(self):
        with patch.object(custodian, "evaluate", side_effect=AssertionError("no second evaluation")):
            custodian.verify(self.panel, self.pin, self.out, self.summary_pin)
        raw = self.report.read_bytes()
        for edit in (lambda d: d.update(purpose="custodian"),
                     lambda d: d.update(independent_acceptance="PASS"),
                     lambda d: d["arms"].pop(),
                     lambda d: d["arms"][0]["metrics"].update(role_hit=True),
                     lambda d: d["arms"][1]["metrics"].update(cpu_total_ms=-1),
                     lambda d: d["arms"][0].update(private_notes="unexpected"),
                     lambda d: d["arms"][2]["metrics"].update(predictor_calls=3.0)):
            doc = json.loads(raw)
            edit(doc)
            data = json.dumps(doc).encode()
            try:
                self.report.write_bytes(data)
                with self.assertRaises(ValueError):
                    custodian.verify(self.panel, self.pin, self.out, sha256(data).hexdigest())
            finally:
                self.report.write_bytes(raw)
        with self.assertRaises(ValueError):
            custodian.verify(self.panel, self.pin, self.out, "0"*64)
        path = self.out / "s88_original.jsonl"
        original = path.read_bytes()
        try:
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                custodian.verify(self.panel, self.pin, self.out, self.summary_pin)
        finally:
            path.write_bytes(original)

    def test_failing_arm_exhausted_budget_or_existing_output_never_publish(self):
        with patch.dict(os.environ, custodian.THREADS):
            with self.assertRaises(FileExistsError):
                custodian.run(self.panel, self.pin, self.out)
            scratch = self.root / "limited"
            scratch.mkdir()
            for field in ("cpu_ms_per_arm", "rss_bytes_per_arm"):
                pin = bundle(scratch, **{field: 1})
                with self.assertRaisesRegex(ValueError, "budget"):
                    custodian.run(scratch, pin, self.root / "failed")
            with patch.object(custodian, "evaluate", return_value=dict(status="NOT_RUN")):
                with self.assertRaisesRegex(ValueError, "NOT_RUN"):
                    custodian.run(self.panel, self.pin, self.root / "failed")
            self.assertEqual(set(self.root.iterdir()), {self.panel, self.out, scratch})

    def test_cli_does_not_echo_private_errors_and_rejects_missing_inputs(self):
        for path in (self.root / "missing-private", self.panel):
            out, err = StringIO(), StringIO()
            argv = ["custodian", "--run", "--panel", str(path), "--manifest-sha256", "0"*64,
                    "--output", str(self.root / "no-results")]
            with patch.object(sys, "argv", argv), redirect_stdout(out), redirect_stderr(err), \
                    self.assertRaises(SystemExit) as stopped:
                custodian.main()
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("NOT_RUN", err.getvalue())
            self.assertNotIn(str(path), out.getvalue()+err.getvalue())
            self.assertEqual(out.getvalue(), "")

    def test_recount_rejects_extra_or_unmeasured_cpu_band_fields(self):
        doc = json.loads(self.report.read_bytes())
        for patch_values in (dict(private_note="unexpected"), dict(p95_ms=10**8)):
            arm = doc["arms"][0]
            arm["metrics"]["cpu_by_length"]["2-4"].update(patch_values)
            with self.subTest(keys=list(patch_values)), self.assertRaises(ValueError):
                custodian._check_arm(arm["key"], arm, self.out, fixtures(), doc)
            doc = json.loads(self.report.read_bytes())

    def test_protocol_verification_cannot_mutate_caller_thread_environment(self):
        before = dict.fromkeys(custodian.THREADS, "3")
        argv = ["custodian", "--run", "--panel", str(self.panel), "--manifest-sha256", self.pin,
                "--output", str(self.root / "unused")]
        with patch.dict(os.environ, before), patch.object(sys, "argv", argv), \
                patch.object(custodian, "run", return_value="fixture"), redirect_stdout(StringIO()):
            custodian.main()
            self.assertEqual({key: os.environ[key] for key in before}, before)
