import unittest

from .benchmark_runtime import experiment, retries


class RuntimeBenchmark(unittest.TestCase):
    def test_retries_and_drift_are_counted_separately(self):
        for mode, expected in (("registry", (0, 32, 32)), ("runtime", (32, 0, 1))):
            observation = retries(mode, 32)
            self.assertEqual(observation["unknowns"], 32)
            self.assertEqual(tuple(observation[key] for key in (
                "mismatches_rejected", "changed_input_calls", "timeout_calls")), expected)
            cost = experiment(mode, 5)
            self.assertEqual((cost["mock_steps"], cost["actual_calls"], cost["generated"]), (10, 0, 0))
            self.assertEqual(cost["wall_us"], sorted(cost["wall_us"]))

    def test_invalid_runs_cannot_be_labeled_as_measurements(self):
        for measure in (experiment, retries):
            for mode, count in (("other", 3), ("runtime", True), ("registry", 0)):
                with self.assertRaises(ValueError):
                    measure(mode, count)
