"""Checks for the opt-in endpoint proposer and its actual downstream projection."""
from copy import deepcopy
from itertools import product
from math import exp
import unittest

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result, validate_span
from s90_lanes.predicate import endpoints


def turn(text):
    return dict(speaker="A", text=text)


class EndpointTests(unittest.TestCase):
    def test_segment_mass_matches_exhaustive_legal_paths(self):
        # Include adjacent predicates, a competing argument and a longer IP tail.
        tags = ["O", "BP", "IP", "Bactor", "Iactor"]
        transitions = [[i - j for j in range(5)] for i in range(5)]
        rows = [[0, 3, 1, -1, 0], [3, 2, 7, 1, 3], [-1, 2, 3, 0, 1], [0, 3, 5, 2, 4]]
        model = dict(tags=tags, transitions=transitions, scale=4)
        for n in (1, 4):
            mass = {(a, b): 0. for a in range(n) for b in range(a + 1, min(n, a + 3) + 1)}
            total = 0.
            for path in product(range(len(tags)), repeat=n):
                if any(k in (2, 4) and (i == 0 or path[i-1] not in (k-1, k))
                       for i, k in enumerate(path)):
                    continue
                value = sum(rows[i][k] for i, k in enumerate(path))
                value += sum(transitions[l][r] for l, r in zip(path, path[1:]))
                weight = exp(value / model["scale"])
                total += weight
                for a, k in enumerate(path):
                    if k == 1:
                        b = a + 1
                        while b < n and path[b] == 2:
                            b += 1
                        if (a, b) in mass:
                            mass[a, b] += weight
            actual = {(a, b): p for p, a, b in endpoints._marginals(rows[:n], model)}
            self.assertEqual(actual.keys(), mass.keys())
            for key in mass:
                self.assertAlmostEqual(actual[key], mass[key] / total, places=12)

    def test_nested_candidates_and_utf16(self):
        turns = [turn("🌱我想取回来，𠀀洗了。")]
        rows = endpoints.predict_candidates(turns)
        spans = {tuple(row["span"]) for row in rows}
        self.assertEqual(len(rows), len(spans))
        self.assertIn((0, 4, 7), spans)
        self.assertIn((0, 4, 5), spans)
        self.assertIn((0, 10, 11), spans)
        for row in rows:
            _, a, b = validate_span(row["span"], turns)
            text = turns[0]["text"].encode("utf-16-le")[2*a:2*b].decode("utf-16-le")
            self.assertNotIn("，", text)
            self.assertTrue(0 < row["score"] <= 1)
            self.assertIn("endpoints", row["evidence"])

    def test_no_fallback_or_invented_predicate(self):
        result = endpoints.decode([turn("☀️!? 2026")])
        for name in ("candidates", "events", "triples", "argument_candidates"):
            self.assertEqual(result[name], [])
        for invalid in ([], [turn("")], [turn("\ud800")]):
            with self.assertRaises(ContractError):
                endpoints.decode(invalid)

    def test_proposals_are_causal_and_bounded(self):
        turns = [turn("我取回来再整理，记得通知大家。" * 3)] * 55
        pool = endpoints.predict_candidates(turns)
        self.assertTrue(pool)
        self.assertLessEqual(len(pool), 192)
        self.assertGreaterEqual(min(c["span"][0] for c in pool), 5)
        for index in range(5, 55):
            self.assertLessEqual(sum(c["span"][0] == index for c in pool), 8)
        self.assertEqual([c for c in pool if c["span"][0] < 50],
                         [c for c in endpoints.predict_candidates(turns[:50]) if c["span"][0] >= 5])

    def test_isolated_end_to_end_projection(self):
        turns = [turn("昨天我买了茶。"), turn("我没有喝。")]
        original = deepcopy(turns)
        baseline = decode_dialogue(turns, route="external_b")
        result = endpoints.decode(turns)
        self.assertEqual(result, validate_result(result, turns))
        self.assertEqual(result, endpoints.decode(turns))
        self.assertEqual(turns, original)
        self.assertEqual(baseline, decode_dialogue(turns, route="external_b"))
        self.assertEqual(baseline["events"], decode_dialogue(turns)["events"])
        offered = {tuple(c["span"]) for c in endpoints.predict_candidates(turns)}
        self.assertEqual(offered, {tuple(c["predicate"]) for c in result["candidates"]})
        self.assertTrue(result["events"])
        self.assertTrue(result["argument_candidates"])
        for event in result["events"]:
            self.assertIn(tuple(event["predicate"]), offered)
            self.assertNotIn("roles", event)
        for a in result["argument_candidates"]:
            self.assertIn(tuple(a["predicate"]), offered)
            self.assertLessEqual(a["span"][0], a["predicate"][0])
        self.assertEqual(result["provenance"]["mode"], "shadow")
