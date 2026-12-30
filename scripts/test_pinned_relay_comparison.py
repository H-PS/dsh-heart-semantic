"""Reject accidental writes and vacuous denials in the combined relay study."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_pinned_relay as study


class RelayControls(TestCase):
    def test_only_document_and_relay_together_cover_all_rollbacks(self):
        cases = study.panel(False)
        self.assertEqual(len(cases), 38)
        self.assertEqual(len(set(cases)), 38)
        totals = [sum(study.late(a, event, reset) for event, reset in cases) for a in study.ARMS]
        self.assertEqual(totals, [16, 4, 10, 0])

    def test_real_peer_and_both_positive_controls(self):
        result = study.worker(11, True)
        proof = result["evidence"]
        self.assertEqual(proof["late"], dict(relay=3, document=1, delivery=1, both=0))
        self.assertEqual(proof["preserved"], dict.fromkeys(study.ARMS, 2))
        self.assertEqual(proof["peer_actions"], 16)
        self.assertTrue(all(result["metrics"][arm]["samples"] == 5 for arm in study.ARMS))

    def test_changed_fields_fail_the_independent_recount(self):
        result = study.worker(11, True)
        result.update(elapsed_ms=10000)
        proof = result["evidence"]
        study.verify_run(result, 11, proof, True)
        for change in (lambda r: r["evidence"]["late"].update(both=False),
                       lambda r: r["evidence"].update(peer_actions=0),
                       lambda r: r["evidence"]["rows"].pop(),
                       lambda r: r["metrics"]["both"].update(samples=4),
                       lambda r: r["metrics"]["both"].update(cpu_p95_ms=float("nan")),
                       lambda r: r.update(peer_rss_kib=0)):
            edited = deepcopy(result)
            change(edited)
            with self.assertRaises(ValueError):
                study.verify_run(edited, 11, proof, True)
