"""Synthetic replay denominators, tampering and rejection checks."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_feedback_recovery as study


class RecoveryComparison(TestCase):
    def test_four_case_calibration_and_changed_evidence(self):
        doc = study.measure(smoke=True)
        study.verify(doc, smoke=True)
        result = doc["runs"][0]["evidence"]
        self.assertEqual(result["cases"], 4)
        self.assertEqual(result["prefixes"], 4+7+8+13+15)
        self.assertEqual(result["continuations"], 7+8+13+15)
        self.assertEqual(result["gaps"], {"submitted": 2, "delivered": 1, "displayed": 2})
        self.assertEqual(result["stale_pin_denied"], result["continuations"])
        self.assertEqual(result["fresh_rebound"], result["pinned_denied"])
        self.assertGreater(result["fresh_rebound"], 4)
        self.assertEqual(result["late_claims"], 3)
        self.assertEqual(result["ordinary_claims"], 1)
        self.assertEqual(result["denied"]["early_reply"], 2)
        self.assertEqual(set(doc["runs"][0]["resources"]), {"fresh", "restore", "single"})
        for mutate in (lambda d: d.update(host="PASS"), lambda d: d.update(external_calls=1),
                       lambda d: d["source_sha256"].clear(), lambda d: d["runs"].clear(),
                       lambda d: d["runs"][0]["evidence"].update(late_claims=4),
                       lambda d: d["runs"][0]["evidence"]["denied"].update(early_reply=True),
                       lambda d: d["runs"][0]["resources"]["restore"].update(cpu_p95_ms=0),
                       lambda d: d["runs"][0]["resources"]["single"].update(cpu_p95_ms=0),
                       lambda d: d["runs"][0]["resources"]["fresh"].update(samples=1),
                       lambda d: d["runs"][0].update(cold_total_ms=float("inf"))):
            bad = deepcopy(doc)
            mutate(bad)
            with self.assertRaises(ValueError):
                study.verify(bad, smoke=True)
        with self.assertRaises(ValueError):
            study.verify(doc, smoke=False)

    def test_full_powerset_has_independent_stage_denominators(self):
        cases = list(study.cases(False))
        self.assertEqual(len(cases), 16)
        self.assertEqual(sum(len(rows)+1 for rows in cases), 192)
        for stage in ("submitted", "delivered", "displayed"):
            self.assertEqual(sum(r.get("resolved") == stage for rows in cases for r in rows), 8)

    def test_rejection_requires_the_specific_contract_error(self):
        with self.assertRaises(ValueError):
            study.denied(lambda: None)
        with self.assertRaises(RuntimeError):
            study.denied(lambda: (_ for _ in ()).throw(RuntimeError("unrelated")))
