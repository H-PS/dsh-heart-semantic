"""Cross-process rehearsal invariants, including nontrivial long-turn controls."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_personality_recovery as study


class RecoveryStudy(TestCase):
    def test_all_continuations_are_bound_to_prefixes(self):
        doc = study.measure(smoke=True)
        study.verify(doc, smoke=True)
        self.assertEqual(doc["controls"]["trajectories"], 3)
        self.assertEqual(doc["controls"]["turns"], 48)
        for run in doc["resources"]:
            self.assertEqual(run["matches"] + 3, run["prefixes"])
            self.assertEqual(run["stale_pins_denied"], run["matches"])
            self.assertEqual(run["retirements_denied"], 3)
            self.assertEqual(run["redeliveries_suppressed"], run["prefixes"])
        for mutate in (lambda x: x.update(model_blind="PASS"),
                       lambda x: x["controls"].update(turns=0),
                       lambda x: x["resources"][0].update(stale_pins_denied=0),
                       lambda x: x["resources"][0].update(p99_ms=0),
                       lambda x: x["resources"][0].update(continuation_sha256="0"*64),
                       lambda x: x["source_sha256"].clear(),
                       lambda x: x["resources"].pop()):
            bad = deepcopy(doc)
            mutate(bad)
            with self.assertRaises(ValueError):
                study.verify(bad, smoke=True)
        with self.assertRaises(ValueError):
            study.verify(doc, smoke=False)

    def test_denied_means_contract_failure(self):
        with self.assertRaises(ValueError):
            study.denied(lambda: None)
        with self.assertRaises(RuntimeError):
            study.denied(lambda: (_ for _ in ()).throw(RuntimeError("unrelated")))
