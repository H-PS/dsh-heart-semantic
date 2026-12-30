"""Exercise both interventions with public, synthetic minimal contrasts."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.eval import worker, compare_arms
from scripts import replay_s90 as replay

TURNS = [dict(speaker="a", text="🌠我以为我买了书。并不是我拿了钥匙。")]
TRANSFER, CONTRAST, MODAL = ("s90-engine-" + x for x in ("transfer", "contrast", "modal"))


class ScopeEvaluation(TestCase):
    def setUp(self):
        self.results = [worker.decode_dialogue(TURNS, route=route) for route in (TRANSFER, CONTRAST, MODAL)]
        self.rows = [{"sample": worker.project(result)} for result in self.results]

    def test_actual_worker_and_projection(self):
        for i, route in enumerate((TRANSFER, CONTRAST, MODAL)):
            output, = worker.measure([TURNS], route=route)["outputs"]
            self.assertEqual(output, self.rows[i]["sample"])
        base, contrast, modal = self.rows
        self.assertEqual(self.results[2]["events"][0]["attribution"]["evidence"]["modality"], [[0, 3, 5]])
        for a, b, scoped in ((base, contrast, False), (contrast, modal, True)):
            counts = replay._scope_changes(a, b, modal=scoped)
            self.assertEqual((counts["events"], counts["changed"], counts["memory_eligible"]), (2, 1, 1))
            self.assertEqual(counts["negated"], int(not scoped))
            self.assertEqual(counts["gained_assertion"], 0)
            self.assertEqual(replay._scope_changes(a, a, modal=scoped)["changed"], 0)

    def test_reject_unverified_or_missing_evidence(self):
        base, contrast, modal = self.results
        for route, result, target, change in (
                (TRANSFER, base, base["events"][0]["attribution"], dict(contrast="denial")),
                (CONTRAST, contrast, contrast["events"][0]["attribution"]["cues"], dict(modality=[])),
                (CONTRAST, contrast, contrast["diagnostics"]["contrastive_negation"], dict(focus=True)),
                (MODAL, modal, modal["events"][0]["attribution"]["evidence"], dict(modality=[[0, 0, 2]])),
                (MODAL, modal, modal["diagnostics"]["modality"], dict(affected=True)),
                (MODAL, modal, modal["provenance"], dict(commit="s90-engine-contrast-v1")),
                (MODAL, modal, modal["diagnostics"], dict(route_mode="shadow"))):
            with self.subTest(route=route, change=change), patch.dict(target, change):
                with self.assertRaises(worker.RouteUnavailable):
                    worker._check_scope(route, result, TURNS)

    def test_replay_rejects_cross_arm_drift_and_silent_promotions(self):
        base, contrast, modal = self.rows
        for key in ("events", "candidates", "argument_candidates", "triples"):
            bad = deepcopy(modal)
            bad["sample"][key].pop()
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay._scope_changes(contrast, bad, modal=True)
        for delta in (dict(predicate=[0, 3, 5]), dict(arguments=[]), dict(unexpected=True),
                      dict(memory_eligible=0), dict(quoted=True), dict(source="reported")):
            with patch.dict(modal["sample"]["events"][0], delta), self.assertRaises(ValueError):
                replay._scope_changes(contrast, modal, modal=True)
        for a, b, scoped in ((base, contrast, True), (modal, contrast, True), (contrast, base, False)):
            with self.assertRaises(ValueError):
                replay._scope_changes(a, b, modal=scoped)
        with self.assertRaises(ValueError):
            replay._scope_changes({}, base, modal=False)

    def test_pinned_weights_and_required_control(self):
        self.assertEqual([r for _, r, _ in compare_arms.SCOPE_CONTROLS], [CONTRAST, MODAL])
        for label, route, extra in compare_arms.SCOPE_CONTROLS:
            self.assertEqual(replay.SCOPE[label][0], route)
            self.assertEqual(extra, compare_arms.TRANSFER_MODELS)
        with self.assertRaisesRegex(ValueError, "requires transfer"):
            replay.audit(None, scope=True)
