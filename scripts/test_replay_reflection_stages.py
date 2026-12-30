"""Paired reflection controls, including controls that should remain undecided."""
from collections import Counter
from copy import deepcopy
from unittest import TestCase

from scripts import replay_reflection_stages as study


class ReplayTests(TestCase):
    def test_panel_counts_and_direct_ablations(self):
        full = list(study.panel(False))
        self.assertEqual(len(full), 105)
        self.assertEqual(len({(k, reason) for k, reason, _, _ in full}), len(full))
        self.assertEqual(Counter(t for _, _, _, t in full), {
            "match": 6, "mismatch": 18, "missing": 45, "unknown": 6,
            "ambiguous": 18, "disputed": 6, "retired": 6})
        for kind, reason, rows, expected in full:
            original = deepcopy(rows)
            for arm in ("split_root", "split_issuer", "pair", "stages"):
                overclaim = ((arm == "split_root" and reason in ("same_root", "cross_slot"))
                             or (arm == "split_issuer" and reason == "same_issuer")
                             or (arm == "pair" and reason == "no_guard"))
                with self.subTest(kind=kind, reason=reason, arm=arm):
                    observed = study.status(study.project(arm, kind, rows))
                    self.assertEqual(observed, "mismatch" if overclaim else expected)
            self.assertEqual(original, rows)

    def test_label_parent_uses_only_the_reported_state(self):
        for kind, reason, rows, _ in study.panel(False):
            expected = reason if reason in ("missing", "unknown") else "mismatch"
            self.assertEqual(study.label(kind, rows), expected)

    def test_four_calibration_scenarios_and_rechecks(self):
        data = study.worker(11, True)
        evidence = data["evidence"]
        self.assertEqual(evidence["cases"], 4)
        self.assertEqual(evidence["roles_verified"], {"2": [221, 256], "3": [3125, 4096]})
        self.assertEqual(evidence["counts"]["journal"]["false_mismatch"], 0)
        self.assertEqual(evidence["counts"]["stages"]["true_mismatch"], 1)
        self.assertEqual(evidence["recovery"]["stale_denied"], 12)
        self.assertEqual(evidence["recovery"]["continued"], 6)
        self.assertEqual(len(data["metrics"]), 6)

    def test_report_rejects_wrong_coverage_witness_resources_and_inputs(self):
        run = study.worker(11, True)
        evidence = run["evidence"]
        run.update(cold_ms=50, elapsed_ms=10000)
        document = dict(study.SCOPE, runs=[run], source_commit="a"*40, inputs=study.inputs())
        study.verify(document, evidence, True)
        changes = (
            lambda d: d["inputs"].pop("s90_lanes/reflection.py"),
            lambda d: d["runs"][0]["evidence"]["controls"].pop(),
            lambda d: d["runs"][0]["evidence"]["controls"][0].update(witness_sha256="changed"),
            lambda d: d["runs"][0]["metrics"].pop("pair"),
            lambda d: d["runs"][0]["metrics"]["label"].update(samples=True),
            lambda d: d["runs"][0].update(seed=23),
            lambda d: d["runs"][0].update(cold_ms=float("inf")),
            lambda d: d["runs"][0]["metrics"]["stages"].update(wall_p99_ms=0),
            lambda d: d.update(external_calls=False),
        )
        for i, change in enumerate(changes):
            copy = deepcopy(document)
            change(copy)
            with self.subTest(i=i), self.assertRaises(ValueError):
                study.verify(copy, evidence, True)
