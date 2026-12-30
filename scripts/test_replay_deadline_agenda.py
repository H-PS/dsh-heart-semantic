from copy import deepcopy
from unittest import TestCase

from scripts import replay_deadline_agenda as study


class DeadlineReplayTests(TestCase):
    def test_exhaustion_counts_windows_once_and_separates_capacity(self):
        case = study.Case(((9, 11), (10, 11), (11, 12)), 1)
        self.assertEqual(study.maximum(case), 2)
        self.assertEqual(study.maximum(case._replace(limit=2)), 3)
        self.assertEqual(study.maximum(case._replace(gate="c", mask=1)), 1)
        self.assertEqual(study.maximum(case._replace(gate="c", mask=2)), 2)

    def test_calibration_recovers_both_counterexamples_without_expanding_capacity(self):
        run = study.compare(smoke=True)
        expected = run["evidence"]
        self.assertEqual(expected["fixed"]["cases"], 2)
        self.assertEqual(expected["varying"]["cases"], 2)
        self.assertEqual(expected["varying"]["arms"]["expiry"]["regressed"], 2)
        self.assertEqual(expected["varying"]["arms"]["guarded"]["delivered"], 6)
        self.assertEqual(expected["fixed"]["arms"]["guarded"]["gap"], 0)
        self.assertGreater(expected["fixed"]["arms"]["parent"]["gap"], 0)
        fresh = study.compare(smoke=True, reverse=True)["evidence"]
        self.assertEqual(expected, fresh)

    def test_wrong_case_body_merge_time_or_state_is_not_a_receipt(self):
        case = study.Case(((9, 13), (10, 11), (11, 12)), 1)
        rows = [("b", "b", 10, 1), ("c", "c", 11, 1), ("a", "a", 12, 2)]
        states = {k: "delivered_local" for k in "abc"}
        study.check_inbox(case, "guarded", rows, states, 3)
        for change in (("b", "bad", 10, 1), ("b", "b", 11, 1), ("b", "b", 10, 2), rows[2]):
            with self.assertRaises(ValueError):
                study.check_inbox(case, "guarded", [change, *rows[1:]], states, 3)
        with self.assertRaises(ValueError):
            study.check_inbox(case, "guarded", rows, dict(states, b="pending"), 3)
        with self.assertRaises(ValueError):
            study.check_inbox(case, "guarded", rows, states, 2)

    def test_false_scope_forged_counters_or_costs_cannot_verify(self):
        one = study.compare(smoke=True)
        expected = dict(one["evidence"], selection=dict(cases=24576, regressed=0))
        doc = dict(study.SCOPE, inputs=study.sources(), source_commit="a"*40,
                   runs=[dict(one, evidence=expected, seed=s, rss_kib=1024, cold_ms=10000.)
                         for s in study.SEEDS])
        study.verify(doc, expected)
        for edit in (lambda d: d.update(host="PASS"), lambda d: d.update(external_calls=False),
                     lambda d: d["inputs"].pop("s90_lanes/proactive.py"),
                     lambda d: d["runs"].pop(), lambda d: d["runs"][0].update(seed=11.),
                     lambda d: d["runs"][0]["evidence"]["selection"].update(regressed=False),
                     lambda d: d["runs"][1].update(cold_ms=0),
                     lambda d: d["runs"][0]["costs_ms"]["tie"].update(cpu=[3, 2, 1]),
                     lambda d: d["runs"][2].update(cases_per_second=float("nan"))):
            bad = deepcopy(doc)
            edit(bad)
            with self.assertRaises(ValueError):
                study.verify(bad, expected)

    def test_identity_exchange_is_counted_even_if_delivery_totals_match(self):
        case = study.Case(((9, 12), (10, 11), (10, 12)), 1, "a", 1)
        data = study.tally([(case, {arm: study.predict(case, arm) for arm in study.ARMS})])
        result = data["arms"]["guarded"]
        self.assertEqual((result["delivered"], result["added"], result["displaced"]), (2, 1, 1))
        self.assertEqual(result["improved"], 0)
