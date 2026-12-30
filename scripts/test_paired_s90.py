"""Paired audit fixtures, using no evaluation records."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.paired_s90 import _load, paired


def _event(actor, **changes):
    event = dict(predicate=[1, 1, 2], roles={"actor": actor}, negated=True, hypothetical=False,
                 quoted=False, source="speaker", factuality="not_asserted", memory_eligible=False)
    return dict(event, **changes)


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.goal = _event([0, 1, 2])
        self.wrong = _event([1, 0, 1], negated=False, memory_eligible=True, factuality="asserted")
        self.rows = [dict(id=name, family="private-fixture", domain="daily", gold=dict(events=[self.goal]))
                     for name in ("scene-1", "scene-2")]

    def test_gains_and_losses_do_not_cancel(self):
        old = {"scene-1": dict(events=[self.goal]), "scene-2": dict(events=[self.wrong])}
        new = {"scene-1": dict(events=[self.wrong]), "scene-2": dict(events=[self.goal])}
        audit = paired(self.rows, old, new)
        transitions = audit["transitions"]
        for name in ("role_hits", "role_errors", "history_hits", "strict_complete", "risk_exact",
                     "risk_false_assertions", "risk_permits", "permits_ineligible"):
            self.assertEqual(transitions[name], dict(added=1, kept=0, removed=1))
        self.assertEqual(transitions["risk_aligned"], dict(added=0, kept=2, removed=0))
        self.assertEqual(audit["family_role_f1"]["daily"], dict(improved=0, unchanged=1, regressed=0, empty=0))
        self.assertNotIn("private-fixture", json.dumps(audit))
        self.assertNotIn("scene-", json.dumps(audit))

    def test_strict_extra_role_and_unaligned_permit(self):
        old = {row["id"]: dict(events=[deepcopy(self.goal)]) for row in self.rows}
        new = deepcopy(old)
        new["scene-1"]["events"][0]["roles"]["time"] = [0, 0, 1]
        new["scene-2"]["events"].append(dict(self.wrong, predicate=[1, 3, 4]))
        audit = paired(self.rows, old, new)
        transitions = audit["transitions"]
        self.assertEqual(transitions["complete"]["kept"], 2)
        self.assertEqual(transitions["strict_complete"]["removed"], 1)
        self.assertEqual(transitions["history_errors"]["added"], 1)
        self.assertEqual(transitions["permits_unaligned"]["added"], 1)
        self.assertEqual(audit["family_role_f1"]["all"]["regressed"], 1)

    def test_missing_or_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired(self.rows, {}, {})
        repeated = self.rows[:1] * 2
        with self.assertRaisesRegex(ValueError, "unpaired"):
            paired(repeated, {"scene-1": {}}, {"scene-1": {}})

    def test_unscorable_negative_family_and_overlapping_risks(self):
        self.goal.update(quoted=True)
        old = {row['id']: dict(events=[self.goal]) for row in self.rows}
        new = {row['id']: dict(events=[]) for row in self.rows}
        changes = paired(self.rows, old, new)['transitions']
        for key in ('risk_exact', 'negated_exact_attribution', 'quoted_exact_attribution'):
            self.assertEqual(changes[key]['removed'], 2)
        for row in self.rows:
            row['gold']['events'] = []
        summary = paired(self.rows, new, old)['family_role_f1']['all']
        self.assertEqual(summary['lost_empty'], 1)
        self.assertEqual(summary['unchanged'], 0)

    def test_unverified_or_changed_archive_cannot_be_compared(self):
        arm = dict(arm='S90-engine', status='VERIFIED', predictions_sha256='same')
        for arms in ([], [arm, arm], [dict(arm, status='NOT_RUN')]):
            with self.assertRaisesRegex(ValueError, 'unverified'):
                _load(Path('.'), arm['arm'], dict(arms=arms))
        with patch('scripts.paired_s90.digest', side_effect=['same', 'changed']), \
                patch('scripts.paired_s90.read_predictions', return_value={}):
            with self.assertRaisesRegex(ValueError, 'during comparison'):
                _load(Path('.'), arm['arm'], dict(arms=[arm]))


if __name__ == "__main__":
    unittest.main()
