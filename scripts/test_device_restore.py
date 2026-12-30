"""The simulation must measure both a protected and an unprotected restore."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import replay_device_restore as restore


class RestoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = restore.run(11, smoke=True)

    def test_only_the_independent_copy_can_deny_old_numbers(self):
        restore.validate(self.record, 11, smoke=True)
        observed = self.record["restore"]
        self.assertEqual(set(observed), {"single", "held", "both_lost"})
        for arm, attempts in (("single", 4), ("held", 0), ("both_lost", 4)):
            self.assertEqual(sum(row[1] for row in observed[arm]), attempts)
        self.assertEqual([row[2:] for row in observed["held"]],
                         [[None, False, "unknown", None, None]] * 4)
        for arm in ("single", "held"):
            self.assertEqual(self.record["retry"][arm]["counts"]["settled"], 3)
            self.assertEqual(self.record["fresh"][arm]["counts"]["attempts"], 4)

    def test_controls_identity_and_non_success_are_not_interchangeable(self):
        for arm, field, value in (("held", 1, False), ("held", 4, "complete"),
                                  ("single", 1, 0), ("both_lost", 0, 77)):
            with self.subTest(arm=arm, field=field):
                mixed = deepcopy(self.record)
                mixed["restore"][arm][0][field] = value
                with self.assertRaises(ValueError):
                    restore.validate(mixed, 11, smoke=True)

    def test_both_racing_retries_are_denied_even_after_the_first_commit_only(self):
        with TemporaryDirectory() as tmp:
            controls = restore.interruptions(Path(tmp))
        self.assertEqual(controls["new"], [0, 1])
        self.assertEqual(controls["after_restore"], [0, 0])
        self.assertEqual(controls["after_cut"], [0, 0])
        self.assertIsNone(controls["local_after_cut"])
        self.assertEqual(controls["retry_after_cut"], [0, None, False, "unknown", None, None])

    def test_restore_archive_needs_original_inputs_and_fresh_runs(self):
        files = restore.sources()
        context = dict(exitcode=76)
        doc = dict(restore.SCOPE, source_commit="c" * 40, controls=context,
                   sources=files, runs=[self.record])
        restore.verify(doc, files, context, smoke=True)
        for key, value in (("source_commit", "bad"), ("controls", {}), ("simulation_only", 1),
                           ("sources", {}), ("runs", [])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                restore.verify(dict(doc, **{key: value}), files, context, smoke=True)
        with self.assertRaises(ValueError):
            restore.verify(doc, files, context, smoke=False)

    def test_leave_both_restored_files_with_an_independent_negative_witness(self):
        bad = deepcopy(self.record)
        bad["restore"]["both_lost"] = bad["restore"]["held"]
        with self.assertRaises(ValueError):
            restore.validate(bad, 11, smoke=True)
        bad = deepcopy(self.record)
        bad["fresh"]["single"] = bad["fresh"]["held"]
        with self.assertRaises(ValueError):
            restore.validate(bad, 11, smoke=True)
