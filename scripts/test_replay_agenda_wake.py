"""Receipt, cost and ablation checks for post-sample rescheduling."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_agenda_wake as replay


class WakeReplayTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = (2, 0, "ready", "positive")
        cls.rows = {arm: replay.trial(cls.case, policy)[0] for arm, policy in replay.ARMS.items()}

    def test_awake_before_peer_deadline(self):
        for arm, obs in self.rows.items():
            replay.validate(self.case, arm, obs)
        self.assertEqual(self.rows["settled"]["delivered"], {"first": 11, "urgent": 13})
        self.assertEqual(self.rows["restart"]["delivered"], {"first": 11, "second": 11})
        self.assertEqual(self.rows["resume"]["delivered"], {"first": 11, "second": 11, "urgent": 13})

    def test_equal_counts_can_hide_replacement(self):
        with self.assertRaises(ValueError):
            replay.validate(self.case, "resume", self.rows["restart"])
        altered = deepcopy(self.rows["resume"])
        altered["delivered"]["urgent"] = altered["final"]["urgent"][1] = 12
        with self.assertRaises(ValueError):
            replay.validate(self.case, "resume", altered)

    def test_no_duplicate_observation_or_fabricated_wait(self):
        for name, item in (("seen", [13, ["urgent"]]), ("waits", 1)):
            with self.subTest(field=name):
                row = deepcopy(self.rows["resume"])
                row[name].append(item)
                with self.assertRaises(ValueError):
                    replay.validate(self.case, "resume", row)

    def test_invalid_receipt_never_counts_as_delivery(self):
        for state, stamp in (("expired", 14), ("delivered_local", 14), ("delivered_local", 10)):
            bad = deepcopy(self.rows["resume"])
            bad["final"]["urgent"] = [state, stamp]
            with self.assertRaises(ValueError):
                replay.validate(self.case, "resume", bad)

    def test_overrun_is_separate_from_avoidable_loss(self):
        case = (1, 2, "edge", "positive")
        obs, _ = replay.trial(case, replay.CatchUpAgenda)
        replay.validate(case, "resume", obs)
        self.assertEqual(obs["delivered"], {"first": 11})
        self.assertEqual(obs["final"]["urgent"], ["expired", 13])
        with self.assertRaises(ValueError):
            replay.validate((1, 1, "edge", "positive"), "resume", obs)

    def test_unconditional_approval_does_not_move_into_observation(self):
        case = (2, 1, "ready", "plain")
        old, _ = replay.trial(case, replay.Restarted)
        new, _ = replay.trial(case, replay.CatchUpAgenda)
        self.assertEqual(old["delivered"]["urgent"], 12)
        self.assertEqual(new["delivered"]["urgent"], 13)
        self.assertEqual(new["seen"], [[10, ["first"]], [11, ["second"]]])

    def test_missing_or_false_cpu_measurement(self):
        values = {k: list(range(1, len(replay.CASES) + 1)) for k in replay.ARMS}
        costs = replay.costs(values)
        self.assertEqual(costs["resume"], {"50": 48, "95": 92, "99": 96})
        for bad in ([], values["resume"][:-1], [True] * 96, [0] * 96):
            with self.assertRaises(ValueError):
                replay.costs(dict(values, resume=bad))

    def test_seed_and_prediction_binding(self):
        runs = [dict(seed=seed, cold_ns=1, wall_ns=2, peak_kib=3, rows=[self.rows],
                     cpu_ns={k: [1] * len(replay.CASES) for k in replay.ARMS}) for seed in replay.SEEDS]
        self.assertEqual(len(replay.combine(runs, [self.rows])), 3)
        for field, bad in (("seed", 11), ("rows", []), ("cold_ns", 2), ("peak_kib", False)):
            with self.subTest(field=field):
                altered = deepcopy(runs)
                altered[1][field] = bad
                with self.assertRaises(ValueError):
                    replay.combine(altered, [self.rows])

    def test_ceiling_arms_are_fixed_before_the_observer_runs(self):
        for elapsed in (0, 1):
            case = (2, elapsed, "ready", "positive")
            for arm, total in (("bound1", 3), ("bound3", 2)):
                row, _ = replay.trial(case, replay.ARMS[arm])
                replay.validate(case, arm, row)
                self.assertEqual(len(row["delivered"]), total)
                self.assertEqual(row["delivered"]["urgent"], 13)
                self.assertEqual(len(row["seen"]), total)

    def test_bound_result_cannot_be_labelled_as_an_unrestricted_arm(self):
        case = (1, 0, "edge", "positive")
        row, _ = replay.trial(case, replay.ARMS["bound1"])
        with self.assertRaises(ValueError):
            replay.validate(case, "resume", row)
