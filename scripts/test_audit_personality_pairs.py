"""Independent ordinal pairing, resource lines and evidence checks."""
from copy import deepcopy
from unittest import TestCase

from scripts import audit_personality_pairs as audit


class PairCosts(TestCase):
    def setUp(self):
        self.order = list(reversed(range(20)))
        self.rows = {key: [[i, 1000 + i, 1000 + i] for i in self.order] for key in audit.ARMS}
        for arm, factor in zip(audit.ARMS, (1, 2, 3, 4, 5), strict=True):
            for sample in self.rows[arm]:
                sample[2] *= factor

    def test_costs_use_ranked_nanoseconds_and_ordinal_pairs(self):
        result = audit.recount(self.rows, self.order)
        self.assertEqual(result["costs"]["legacy"]["cpu_p95_ms"], .001018)
        self.assertEqual(result["costs"]["legacy"]["wall_p99_ms"], .001019)
        self.assertEqual(result["lower"]["p95_over_parent"], .5)
        self.assertEqual(result["higher"]["p95_over_parent"], .6)
        self.assertEqual(result["lower"]["faster"], 20)
        self.assertEqual(result["lower"]["median_saved_ns"], 2019)
        self.assertFalse(result["lower"]["within_reference"])
        self.assertFalse(result["higher"]["within_reference"])

    def test_mismatched_or_reused_samples_fail(self):
        for edit in (lambda s: s["legacy"].reverse(),
                     lambda s: s["lower"].pop(),
                     lambda s: s["higher"][-1].__setitem__(0, False),
                     lambda s: s["json_lower"][4].__setitem__(1, 0),
                     lambda s: s["json_higher"][3].__setitem__(2, 23.0),
                     lambda s: s.update(lower=s["json_lower"])):
            changed = deepcopy(self.rows)
            edit(changed)
            with self.assertRaises(ValueError):
                audit.recount(changed, self.order)

    def test_each_direction_needs_two_lower_p95_values(self):
        runs = [{"lower": {"p95_over_parent": lo, "within_reference": ok},
                 "higher": {"p95_over_parent": hi, "within_reference": True}}
                for lo, hi, ok in ((1, .9, True), (1, .95, True), (.8, 1.1, False))]
        self.assertEqual(audit.verdict(runs), dict(wins={"lower": 1, "higher": 2},
                                                   keep=False, all_within_reference=False))
        runs[0]["lower"]["p95_over_parent"] = .97
        self.assertEqual(audit.verdict(runs), dict(wins={"lower": 2, "higher": 2},
                                                   keep=True, all_within_reference=False))
