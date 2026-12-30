"""Controls for the isolated device replay and its evidence checker."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import replay_device_receipts as replay


class Controls(unittest.TestCase):
    def test_each_ablation_has_a_distinct_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            for arm, repeats, settlements in (("parent", 4, 0), ("finish", 1, 3),
                                               ("reserve", 0, 0), ("full", 0, 3)):
                with self.subTest(arm=arm):
                    book = replay.create(Path(tmp), arm)
                    cases = replay.cases(smoke=True)
                    first = [replay.trial(arm, book, c, "first") for c in cases]
                    self.assertEqual([r[1] for r in first], ["complete", "partial", "unknown", None])
                    retry = [replay.trial(arm, book, c, "retry") for c in cases]
                    self.assertEqual(sum(r[0] for r in retry), repeats)
                    self.assertEqual(sum(r[2] is True for r in retry), settlements)

    def test_empty_return_is_not_a_duplicate_denial(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = replay.create(Path(tmp), "full")
            c = replay.cases(smoke=True)[0]
            replay.trial("full", book, c, "first")
            with patch.object(replay.RecordedSimulator, "simulate", return_value=None):
                with self.assertRaises(ValueError):
                    replay.trial("full", book, c, "retry")

    def test_wrong_journal_does_not_count_as_successful_suppression(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = replay.create(Path(tmp), "full")
            c = replay.cases(smoke=True)[0]
            replay.trial("full", book, c, "first")
            with self.assertRaises(ValueError):
                replay.trial("full", replace(book, generation="different"), c, "retry")

    def test_pair_checker_rejects_missing_dedup_and_timing_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = replay.create(Path(tmp), "full")
            files = {"full": book}
            cases = replay.cases(smoke=True)
            for case in cases:
                replay.trial("full", book, case, "first")
            record = replay.measure("retry", 11, files, cases)
            replay.validate(record, "retry", 11, ("full",), cases)
            for key, replacement in (("duplicate_attempts", 1), ("settled", True)):
                modified = deepcopy(record)
                modified["full"]["counts"][key] = replacement
                with self.assertRaises(ValueError):
                    replay.validate(modified, "retry", 11, ("full",), cases)
            for index, value in ((0, 999), (1, True), (2, 0)):
                modified = deepcopy(record)
                modified["full"]["samples"][0][index] = value
                with self.assertRaises(ValueError):
                    replay.validate(modified, "retry", 11, ("full",), cases)

    def test_validator_checks_each_case_before_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            book = replay.create(Path(tmp), "full")
            cases = replay.cases(smoke=True)
            for case in cases:
                replay.trial("full", book, case, "first")
            correct = replay.trial
            def mixed(*args):
                row = correct(*args)
                if row[3] == "partial":
                    row[3] = "complete"
                return row
            with patch.object(replay, "trial", side_effect=mixed), self.assertRaises(ValueError):
                replay.measure("retry", 11, {"full": book}, cases)

    def test_real_worker_exit_and_competing_writers(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = replay.interruptions(Path(tmp))
        self.assertEqual(result["contenders"], [0, 1])
        self.assertEqual(result["retry_attempts"], [0, 0, 0, 0])
        self.assertEqual(result["settled"], [False, False, False, True])
        self.assertEqual(result["status"], ["unknown"] * 3 + ["complete"])

    def test_separate_interpreters_and_cold_costs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = replay.processes(Path(tmp), seed=11, smoke=True)
        replay.check_run(run, seed=11, smoke=True)
        self.assertEqual(run["phases"]["retry"]["arms"]["finish"]["counts"]["missing"], 1)
        with self.assertRaises(ValueError):
            corrupt = deepcopy(run)
            corrupt["phases"]["retry"]["elapsed_ns"] = 1
            replay.check_run(corrupt, seed=11, smoke=True)

    def test_source_and_phase_completeness_before_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = replay.processes(Path(tmp), seed=11, smoke=True)
        files = replay.sources()
        doc = dict(replay.SCOPE, source_commit="a" * 40, sources=files, runs=[run],
                   interruptions={"checked": True})
        replay.verify(doc, files, {"checked": True}, smoke=True)
        for key, bad in (("source_commit", ""), ("sources", {}), ("runs", []),
                         ("interruptions", {"checked": 1}), ("simulation_only", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify(dict(doc, **{key: bad}), files, {"checked": True}, smoke=True)
