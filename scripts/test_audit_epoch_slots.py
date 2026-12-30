"""The new daily witness may change only the registration in the SLOTS16 read set."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import json

from checks import s90_suite as suite
from scripts import audit_epoch_slots as study


class EpochSlots(TestCase):
    def setUp(self):
        self.record = json.loads(study.EXTRACT.read_bytes())
        self.paths = self.record["group"]["read_paths"]
        self.now = suite.file_hashes(self.paths)
        self.current = json.loads(study.PRIOR.read_bytes())["current"]
        self.current["observed_sha256"] = suite.read_digest(self.paths, self.now)
        self.current["source_sha256"][study.RUNNER] = self.now[study.RUNNER]

    def check(self):
        return study.reconcile(self.current, self.paths, self.now)

    def test_reconcile_keeps_the_original_status_and_bytes(self):
        before = deepcopy((self.current, self.paths, self.now))
        result = self.check()
        self.assertEqual(result["current"], self.current)
        self.assertEqual(result["previous_observed_sha256"], self.record["group"]["runs"][0]["read_sha256"])
        self.assertEqual(result["current"]["original_status"], "BLOCKED_VERSION")
        self.assertIs(result["current"]["retired"], False)
        self.assertEqual(result["observed_inputs"], 55)
        self.assertEqual(result["added"], ["person_epoch"])
        self.assertEqual(before, (self.current, self.paths, self.now))

    def test_another_input_change_cannot_be_cleared_by_updating_its_hash(self):
        self.now["scripts/research_support16.py"] = "f"*64
        self.current["observed_sha256"] = suite.read_digest(self.paths, self.now)
        with self.assertRaisesRegex(ValueError, "read set"):
            self.check()

    def test_version_waiver_compensating_edits_and_truthy_counts_are_rejected(self):
        for change in (lambda c: c.update(retired=0), lambda c: c.update(original_status="PASS"),
                       lambda c: c["full"].update(not_selected=[121, 92]),
                       lambda c: c["full"]["rejected"].update(boolean_pair=True),
                       lambda c: c.update(observed_sha256=self.record["group"]["runs"][0]["read_sha256"])):
            with patch.dict(self.current, deepcopy(self.current)):
                change(self.current)
                with self.assertRaises(ValueError):
                    self.check()

    def test_archive_extract_and_probe_body_must_match(self):
        read = Path.read_bytes
        for file in (study.EXTRACT, study.PRIOR, suite.ROOT / study.RUNNER):
            with self.subTest(name=file.name):
                def edit(path):
                    raw = read(path)
                    if path == file:
                        return (raw.replace(b"hidden message", b"changed message")
                                if file.name.endswith(".py") else raw + b" ")
                    return raw
                with patch.object(Path, "read_bytes", edit), self.assertRaises(ValueError):
                    self.check()

    def test_reconstructed_runner_passes_its_original_rotation_cases(self):
        self.assertEqual(study.legacy_tests(), 10)
