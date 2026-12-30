from copy import deepcopy
from unittest import TestCase


class HistoryStudy(TestCase):
    def test_calibrated_controls(self):
        from scripts import replay_evolution_feedback as study
        self.assertEqual(len(list(study.cases())), 144)
        run = study.worker(smoke=True)
        proof = run["evidence"]
        self.assertEqual(proof["nominated"], [4, 3, 2, 1])
        self.assertEqual(proof["valid"], [1, 1, 1, 1])
        self.assertEqual(proof["published"], 2)
        self.assertEqual(len(proof["decisions"]), 10)
        study.verify(run, proof, True)
        for edit in (lambda r: r["costs"]["original"].update(samples=3),
                     lambda r: r["costs"]["joined"].update(cpu=[2, 1, 1]),
                     lambda r: r["evidence"]["decisions"].pop(),
                     lambda r: r["evidence"]["cases"][0]["outputs"].update(joined=False)):
            changed = deepcopy(run)
            edit(changed)
            with self.assertRaises(ValueError):
                study.verify(changed, proof, True)
