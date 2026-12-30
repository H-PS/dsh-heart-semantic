"""Source changes outside the appended daily Probe declarations stay blocked."""
from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from checks import s90_suite as suite
from scripts import audit_slots_continuity as audit


class ContinuityTests(TestCase):
    def test_additions_are_declarations_only_and_restore_r49_verbatim(self):
        current = Path(suite.__file__).read_bytes()
        previous, added = audit.split_runner(current)
        self.assertEqual(suite.digest(previous), audit.old.RUNNER_SHA)
        self.assertEqual(added[0], "feedback_watermark")
        self.assertEqual(added, list(suite.PROBES)[59:])
        for changed in (current+b"\n", current.replace(b'"draft_relay":', b'"other":'),
                        current.replace(b'"feedback_watermark":', b'"draft_relay":'),
                        current.replace(b'"23/29"', b'str("23/29")'),
                        current.replace(b'"feedback_watermark": Probe(', b'"feedback_watermark": Other(')):
            self.assertNotEqual(current, changed)
            with self.assertRaises(ValueError):
                audit.split_runner(changed)

    def test_reconstructed_history_checks_own_imports(self):
        payload = audit.isolate()
        self.assertEqual(payload["tests"], 7)
        self.assertEqual(payload["imports"]["scripts.test_audit_sealed_slots"],
                         "scripts/test_audit_sealed_slots.py")
        self.assertNotIn("scripts.audit_slots_continuity", payload["imports"])

    def test_new_framework_drift_prevents_any_child_process(self):
        raw = Path.read_bytes
        for path in (audit.EXTRACT, audit.old.OUTPUT, suite.ROOT / "scripts/test_audit_sealed_slots.py"):
            def drift(file):
                return raw(file) + (b" " if file == path else b"")
            with patch.object(Path, "read_bytes", drift), patch.object(audit.subprocess, "run") as run:
                with self.assertRaises(ValueError):
                    audit.isolate()
                run.assert_not_called()

    def test_byte_exact_result_required_even_if_hashes_are_current(self):
        record = json.loads(audit.EXTRACT.read_bytes())
        group = record["group"]
        inputs = suite.file_hashes(group["read_paths"])
        raw = json.loads(audit.old.OUTPUT.read_bytes())["current"]
        raw["source_sha256"][audit.RUNNER] = inputs[audit.RUNNER]
        raw["observed_sha256"] = suite.read_digest(group["read_paths"], inputs)
        for result in group["runs"]:
            result["read_sha256"] = raw["observed_sha256"]
        audit.reconcile(raw, group, inputs)
        for kind in ("read", "input", "count", "type", "seed", "test", "declaration"):
            changed, part, files = deepcopy(raw), deepcopy(group), inputs.copy()
            if kind == "read":
                part["runs"][-1]["read_sha256"] = "bad"
            elif kind == "input":
                files["scripts/research_support16.py"] = "bad"
            elif kind == "count":
                changed["full"]["not_selected"] = [121, 92]
            elif kind == "type":
                changed["retired"] = 0
            elif kind == "seed":
                part["runs"][0]["seed"] = 23
            elif kind == "test":
                part["runs"][0]["tests_ms"].clear()
            else:
                part["invariant"] = "changed"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                audit.reconcile(changed, part, files)

    def test_report_rejects_live_inventory_drift_and_wrong_source_receipt(self):
        with patch.object(suite, "current", side_effect=ValueError("outdated manifest")), \
                patch.object(audit, "diagnostic") as run:
            with self.assertRaisesRegex(ValueError, "outdated manifest"):
                audit.measure()
            run.assert_not_called()
        with patch.object(audit, "RECEIPT", audit.EXTRACT), self.assertRaises(ValueError):
            audit.baseline()

    def test_child_must_load_exact_framework_and_use_isolated_python(self):
        execute = audit.subprocess.run

        def drift(cmd, **options):
            self.assertTrue({"-I", "-S", "-B"} <= set(cmd))
            self.assertEqual(options["env"], {})
            self.assertNotEqual(options["cwd"], suite.ROOT)
            result = execute(cmd, **options)
            info = json.loads(result.stdout)
            info["imports"]["scripts.test_audit_sealed_slots"] = "scripts/other.py"
            result.stdout = json.dumps(info)
            return result

        with patch.object(audit.subprocess, "run", drift), self.assertRaisesRegex(ValueError, "import set"):
            audit.isolate()
