"""Replaying the old rotation must not borrow the installed working tree."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_epoch_slots as epoch
from scripts import audit_sealed_slots as audit


class IsolationTests(TestCase):
    def test_legacy_rotation_loads_only_pinned_files_in_a_clean_interpreter(self):
        run = subprocess.run

        def inspect(args, **options):
            self.assertTrue({"-I", "-S", "-B"} <= set(args))
            self.assertNotIn("PYTHONPATH", options["env"])
            root = Path(options["cwd"])
            self.assertNotEqual(root, epoch.suite.ROOT)
            exported = root / "scripts/export_s90_matrix.py"
            self.assertEqual(epoch.suite.digest(exported.read_bytes()), audit.EXPORT_SHA)
            return run(args, **options)

        with patch.object(subprocess, "run", inspect):
            info = audit.isolated_tests()
        self.assertEqual(info["tests"], 10)
        self.assertEqual(info["imports"]["scripts.export_s90_matrix"], "scripts/export_s90_matrix.py")
        self.assertIn("checks.s90_suite", info["imports"])
        self.assertIn("scripts.audit_slots_pin16", info["imports"])

    def test_framework_drift_is_rejected_before_launch(self):
        read = Path.read_bytes
        for name in ("scripts/export_s90_matrix.py", "scripts/test_audit_slots_rotation.py"):
            def drift(path):
                return read(path) + (b"\n" if path == epoch.suite.ROOT / name else b"")
            with self.subTest(name=name), patch.object(Path, "read_bytes", drift), \
                    patch.object(subprocess, "run") as run, self.assertRaisesRegex(ValueError, "input drift"):
                audit.isolated_tests()
            run.assert_not_called()

    def test_fallback_cannot_supply_a_missing_exporter(self):
        run = subprocess.run

        def omit(args, **options):
            (Path(options["cwd"]) / "scripts/export_s90_matrix.py").unlink()
            options["env"]["PYTHONPATH"] = str(epoch.suite.ROOT)
            return run(args, **options)

        with patch.object(subprocess, "run", omit), self.assertRaisesRegex(ValueError, "rotation failed"):
            audit.isolated_tests()

    def test_import_map_rejects_a_package_substitution_and_a_missing_result(self):
        run = subprocess.run
        for mode in ("package", "omitted", "count"):
            def substitute(*args, **kwargs):
                result = run(*args, **kwargs)
                data = json.loads(result.stdout)
                if mode == "package":
                    data["imports"]["s90_lanes"] = "s90_lanes/argument/__init__.py"
                elif mode == "omitted":
                    del data["imports"]["scripts.export_s90_matrix"]
                else:
                    data["tests"] -= 1
                result.stdout = json.dumps(data)
                return result

            with self.subTest(mode=mode), patch.object(subprocess, "run", substitute), \
                    self.assertRaisesRegex(ValueError, "unexpected project imports"):
                audit.isolated_tests()

    def test_measured_rows_and_previous_auditor_are_both_bound(self):
        original = json.loads(epoch.OUTPUT.read_bytes())
        group = json.loads(audit.EXTRACT.read_bytes())["group"]
        manifest = dict(commit="1"*40, groups=dict(slots=group))
        for change in ("none", "recount", "auditor"):
            with self.subTest(change=change):
                current = deepcopy(original["current"])
                hashes = epoch.suite.file_hashes(group["read_paths"])
                current["source_sha256"][epoch.RUNNER] = hashes[epoch.RUNNER]
                current["observed_sha256"] = epoch.suite.read_digest(group["read_paths"], hashes)
                if change == "recount":
                    current["full"]["not_selected"] = [121, 92]
                read = Path.read_bytes
                def drift(path):
                    return read(path) + (b" " if change == "auditor" and path == Path(epoch.__file__) else b"")
                with patch.object(epoch.suite, "current", return_value=manifest), \
                        patch.object(epoch.prior.legacy, "measure", return_value=current), \
                        patch.object(Path, "read_bytes", drift):
                    if change == "none":
                        result = audit.measure()
                        self.assertEqual(result["observed_inputs"], 55)
                        self.assertEqual(result["current"], current)
                        self.assertEqual(result["current"]["full"], original["current"]["full"])
                        self.assertEqual(result["historical_epoch"]["tests"], 5)
                        self.assertEqual(result["suite_commit"], manifest["commit"])
                    else:
                        with self.assertRaises(ValueError):
                            audit.measure()

    def test_reject_any_change_to_runner_or_group_even_with_new_observed_digest(self):
        record = json.loads(audit.EXTRACT.read_bytes())
        paths = record["group"]["read_paths"]
        now = epoch.suite.file_hashes(paths)
        archived = json.loads(epoch.OUTPUT.read_bytes())
        for name in (epoch.RUNNER, "scripts/research_support16.py"):
            with self.subTest(name=name):
                edited = dict(now, **{name: "0"*64})
                current = deepcopy(archived["current"])
                current["source_sha256"][epoch.RUNNER] = edited[epoch.RUNNER]
                current["observed_sha256"] = epoch.suite.read_digest(paths, edited)
                with self.assertRaisesRegex(ValueError, "changed read set"):
                    audit.reconcile(current, paths, edited)

    def test_epoch_test_process_uses_its_own_runner_and_exporter(self):
        info = audit.isolated_tests(epoch_tests=True)
        self.assertEqual(info["tests"], 5)
        self.assertEqual(info["imports"]["scripts.audit_epoch_slots"], "scripts/audit_epoch_slots.py")
        self.assertEqual(info["imports"]["scripts.export_s90_matrix"], audit.EXPORT)
        self.assertEqual(info["framework_sha256"][audit.EXPORT], audit.EXPORT_SHA)
