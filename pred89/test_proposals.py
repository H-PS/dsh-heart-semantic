"""Runtime proposal checks using the same offline head as the S89 adapters."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from joint89.run import MAX_EXTRA_PREDICATES
from pred89 import propose
from s90_integrated import baselines
from s90_integrated.schema import validate_span


class ProposalTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.head = baselines._read(baselines.HEAD)

    def setUp(self):
        self.turns = [dict(speaker="甲", text="🧵我买书。"), dict(speaker="乙", text="𠀀我读书。")]

    def test_public_fields_and_offsets_in_each_turn(self):
        for ti in range(2):
            rows = propose.propose(self.turns, ti, [], model=self.head)
            self.assertEqual(rows, propose.propose(self.turns[:ti + 1], ti, [], model=self.head))
            self.assertIn([ti, 3, 4], [row["predicate"] for row in rows])
            self.assertEqual(len({tuple(r["predicate"]) for r in rows}), len(rows))
            for row in rows:
                self.assertEqual(set(row), {"predicate", "prob"})
                self.assertEqual(row["predicate"], validate_span(row["predicate"], self.turns))
                self.assertEqual(row["predicate"][0], ti)
                self.assertIsInstance(row["prob"], float)
                self.assertTrue(0 <= row["prob"] <= 1)
            scores = [row["prob"] for row in rows]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_only_exact_integer_predicates_suppress_a_proposal(self):
        rows = propose.propose(self.turns, 0, [], model=self.head)
        target = [0, 3, 4]
        self.assertIn(target, [r["predicate"] for r in rows])
        for pred in ([False, 3, 4], [0, "3", 4], [0, 3.9, 4], [0, 3, float("inf")],
                     [1, 3, 4], [0, 1, 4]):
            with self.subTest(pred=pred):
                base = [dict(predicate=pred, span=target, role="theme")]
                self.assertEqual(propose.propose(self.turns, 0, base, model=self.head), rows)
        base = [dict(predicate=tuple(target), span=[0, 4, 5], role="theme")]
        self.assertEqual(propose.propose(self.turns, 0, base, model=self.head),
                         [r for r in rows if r["predicate"] != target])

    def test_invalid_turn_is_never_coerced_to_an_ordinal(self):
        for ti in (False, True, 0.0, "1", None, -1, 2):
            with self.subTest(ti=ti):
                self.assertEqual(propose.propose(self.turns, ti, [], model=self.head), [])

    def test_proposal_limit_matches_joint_consumer(self):
        turns = [dict(speaker="甲", text="请帮我收拾房间再整理桌子。")]
        expected = propose.propose(turns, 0, [], model=self.head)
        self.assertEqual(len(expected), MAX_EXTRA_PREDICATES)
        for cap in (-1, 0, 3, MAX_EXTRA_PREDICATES + 5):
            with self.subTest(cap=cap):
                head = dict(self.head, max_candidates=cap)
                self.assertEqual(propose.propose(turns, 0, [], model=head), expected[:max(cap, 0)])

    def test_real_joint_adapters_keep_all_offered_predicates(self):
        original = propose.propose
        before = deepcopy(self.turns)
        for predict in (baselines.local_s89_fit88, baselines.local_s89_link87):
            offered = set()
            proposed = set()

            def observe(turns, ti, base_rows, *, model):
                self.assertEqual(turns, before[:ti + 1])
                offered.update(tuple(r["predicate"]) for r in base_rows)
                rows = original(turns, ti, base_rows, model=model)
                proposed.update(tuple(r["predicate"]) for r in rows)
                return rows

            with self.subTest(route=predict.__name__), patch.object(propose, "propose", side_effect=observe):
                result = predict(self.turns)
                self.assertEqual(self.turns, before)
                self.assertEqual({p[0] for p in proposed}, {0, 1})
                self.assertTrue(offered)
                self.assertTrue(proposed.isdisjoint(offered))
                self.assertEqual([r["predicate"] for r in result["candidates"]],
                                 [list(p) for p in sorted(offered | proposed)])
                for row in result["candidates"]:
                    self.assertEqual(row["status"], "candidate")
                    self.assertEqual(row["predicate"], validate_span(row["predicate"], self.turns))

    def test_local_scope_suppresses_modal_and_negative_heads(self):
        cases = (
            ("我不能去。", {"能去", "能"}, "去"),
            ("我不会开车。", {"会开", "会"}, "开车"),
            ("我不想买票。", {"想买", "想"}, "买"),
            ("我没有收到信。", {"没有", "没"}, "收到"),
            ("我不打算修理。", {"打算", "打"}, "修理"),
        )
        for text, blocked, retained in cases:
            with self.subTest(text=text):
                rows = propose.propose([dict(speaker="甲", text=text)], 0, [], model=self.head)
                surfaces = {text[row["predicate"][1]:row["predicate"][2]] for row in rows}
                self.assertTrue(blocked.isdisjoint(surfaces), (text, surfaces))
                self.assertIn(retained, surfaces)
