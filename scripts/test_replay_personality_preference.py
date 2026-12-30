from unittest import TestCase


class PreferenceReplayTests(TestCase):
    def test_effects_and_unchanged_packets(self):
        from scripts import replay_personality_preference as replay
        measured = replay.worker(11, small=True)
        scores = measured["scores"]
        self.assertEqual(scores["control_count"], 6)
        self.assertEqual(scores["false_releases"], {"parent": 10, "entry": 2, "full": 0})
        self.assertEqual(scores["errors"]["entry"], {"late_denial": 1, "late_change": 1})
        self.assertEqual(scores["errors"]["full"], {})
        for arm in replay.ARMS:
            self.assertEqual(measured["cost"][arm]["samples"], 6)
        self.assertEqual(len(scores["controls"]), 6)

    def test_refuse_wrong_reason_and_changed_controls(self):
        from scripts import replay_personality_preference as replay
        from unittest.mock import patch
        from s90_integrated.schema import ContractError
        with patch.object(replay.PreferenceSession, "begin", side_effect=ContractError("other")):
            with self.assertRaisesRegex(ContractError, "other"):
                replay.trial("full", "temporary", "daily", "length")
        with self.assertRaisesRegex(ValueError, "control drift"):
            replay.compare("valid", "daily", "length", {"parent": "a", "entry": "b", "full": "a"})

    def test_validation_recomputes_controls_and_costs(self):
        from copy import deepcopy
        from scripts import replay_personality_preference as replay
        measured = replay.worker(11, small=True)
        scores = measured["scores"]
        replay.validate(measured, scores, 11, repeats=1)
        for kind in ("release", "packet", "missing", "time", "seed"):
            bad = deepcopy(measured)
            if kind == "release":
                bad["scores"]["false_releases"]["full"] = False
            elif kind == "packet":
                bad["scores"]["controls"]["valid/daily/length"] = "changed"
            elif kind == "missing":
                bad["timings"]["full"].pop()
            elif kind == "time":
                bad["cost"]["full"]["cpu_p95_ms"] = 0.0
            else:
                bad["seed"] = 23
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                replay.validate(bad, scores, 11, repeats=1)
