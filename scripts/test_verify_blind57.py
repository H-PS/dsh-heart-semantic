"""Tamper and counterfactual controls for the archived BLIND57 recount."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import blind57, verify_blind57 as replay


class SecondCount(TestCase):
    def test_independent_of_preregistered_inference_and_scoring(self):
        with patch.object(blind57, "infer", side_effect=AssertionError), \
                patch.object(blind57, "measure", side_effect=AssertionError), \
                patch.object(blind57.blind55, "score", side_effect=AssertionError):
            checked = replay.verify()
        self.assertEqual(sum(arm["checked"] for arm in checked.values()), 2433)
        self.assertEqual(checked["postposition"]["diagnostics"]["reachable_inactive"], 11)
        self.assertEqual(checked["shared"]["totals"]["negative_alarm"], 1)
        self.assertEqual(checked["guard"]["diagnostics"]["denial_asserted"], 2)

    def test_rejects_changed_counts_and_projection(self):
        pin = replay.read("freeze", replay.FREEZE)
        report = replay.read("results", replay.RESULT)
        report["arms"]["guard"]["metrics"]["negative"]["hit"] += 1
        with patch.object(replay, "read", side_effect=[pin, report]), self.assertRaisesRegex(
                ValueError, "metric cells"):
            replay.verify()
        report["arms"]["guard"]["observations"].pop()
        with patch.object(replay, "read", side_effect=[pin, report]), self.assertRaisesRegex(
                ValueError, "projection"):
            replay.verify()

    def test_geometry_and_unavailable_edges(self):
        row = dict(turns=[dict(text="🧺里有青椒"), dict(text="搁了")])
        place, theme, p = [0, 0, 2], [0, 4, 6], [1, 0, 1]
        links = [[p, place]]
        obs = dict(candidates=[p], events=[p], eligible=[], pool=links, emitted=links,
                   active=links, derived=links, pairs=[[place, theme]], writable=[],
                   facts=[dict(predicate=p, negated=False, quoted=False, factuality="asserted")])
        replay.extract(row, obs)
        for broken in (dict(active=[]), dict(active=links*2), dict(derived=[]), dict(pairs=[]),
                       dict(pairs=[[[0, 0, 1], theme]]), dict(pairs=[[place, [0, 4, 7]]]),
                       dict(active=[[[True, 0, 1], place]]), dict(derived=[[p, [False, 0, 2]]]),
                       dict(facts=[]), dict(eligible=[p]), dict(writable=["bad digest"])):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                replay.extract(row, obs | broken)

    def test_family_pairing_and_changed_frame_multisets(self):
        rows = list(replay.blind57_data.cases())[:4]
        before = []
        for row in rows:
            p = list(row["predicate"])
            links = [[p, list(row["source"])]]
            before.append(dict(candidates=[p], events=[p], eligible=[p], pool=links,
                               emitted=links, active=[], derived=[], pairs=[], writable=["a"*64]*2,
                               facts=[dict(predicate=p, negated=False, quoted=False, factuality="asserted")]))
        after = deepcopy(before)
        after[1]["emitted"] = []
        after[2]["emitted"] = []
        after[3]["writable"][0] = "b"*64
        old, _ = replay.count(rows, before, before)
        result, _ = replay.count(rows, after, before)
        self.assertEqual(old["all"]["pair_exact"], 0)
        self.assertEqual(result["all"]["pair_exact"], 1)
        self.assertEqual(result["all"]["lost_wrong"], 1)
        self.assertEqual(result["all"]["lost_hit"], 1)
        self.assertEqual(result["all"]["writable_added"], 1)
        self.assertEqual(result["all"]["writable_lost"], 1)
