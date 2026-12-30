"""Rebuild relay histories with matched ablations, including fresh choices."""
from copy import deepcopy
from unittest import TestCase


class RelayHistoryControls(TestCase):
    def test_visible_header_can_still_guard_revisions_without_id_history(self):
        from scripts import replay_relay_history as study

        held, _ = study.attempt(0, 0, False, "pas_only", "peer")
        removed, _ = study.attempt(0, 0, True, "pas_only", "peer")
        self.assertEqual(held["revised"], ["clarify"])
        self.assertFalse(held["revised_edit"])
        self.assertEqual(removed["revised"], ["tool_request"])
        self.assertTrue(removed["revised_edit"])
        self.assertFalse(held["remembered"] or removed["remembered"])

    def test_two_header_states_and_independent_barriers(self):
        from scripts import replay_relay_history as study

        result = study.worker(11, smoke=True)
        proof = result["evidence"]
        self.assertEqual(proof["restricted"], dict(continuous=2, pas_only=0, recovery=2))
        self.assertEqual(proof["fresh"], dict.fromkeys(study.ARMS, 2))
        self.assertEqual(proof["replays"], dict.fromkeys(study.ARMS, 0))
        self.assertEqual(proof["barriers"], {
            "clock": [False, True], "lock": [False, True], "withdrawal": [False, True]})
        study.verify(result, 11, proof, smoke=True)
        for mutate in (
            lambda r: r["evidence"]["rows"].pop(),
            lambda r: r["evidence"]["fresh"].update(recovery=0),
            lambda r: r["evidence"]["replays"].update(recovery=False),
            lambda r: r["evidence"]["barriers"]["clock"].reverse(),
            lambda r: r["metrics"]["recovery"].update(samples=0),
            lambda r: r["metrics"]["continuous"].update(cpu_p95_ms=float("inf")),
            lambda r: r.update(rss_kib=True),
        ):
            with self.subTest(mutation=mutate), self.assertRaises(ValueError):
                changed = deepcopy(result)
                mutate(changed)
                study.verify(changed, 11, proof, smoke=True)
