from copy import deepcopy
from random import Random
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.predicate import consensus, retention, window
from s90_lanes.predicate.tests.test_window83 import DENSE, turns


class FairAdmission(TestCase):
    def test_all_slots_used_and_no_starved_group(self):
        rng = Random(85)
        for _ in range(80):
            widths = [rng.randrange(9) for _ in range(rng.randrange(51))]
            groups = [[dict(span=[0, start, start + 1], evidence=[], score=rng.random())
                       for start in range(width)] for width in widths]
            for order in retention.ORDERS:
                counts = retention.allocate(groups, order)
                self.assertEqual(sum(counts), min(sum(widths), 192))
                for count, width in zip(counts, widths):
                    self.assertLessEqual(count, width)
                    self.assertGreaterEqual(count, min(3, width))
                    if count < width:
                        self.assertLessEqual(max(counts), count + 1)

    def test_last_layer_does_not_prioritize_an_alternative_over_an_active_span(self):
        active = dict(span=[0, 0, 1], evidence=[], score=.2)
        dormant = dict(span=[0, 0, 1], evidence=[consensus.ALT], score=.45)
        groups = [[active] * 3 + [dormant if index < 8 else active] for index in range(50)]
        self.assertEqual(retention.allocate(groups), [4] * 42 + [3] * 8)
        for order in ("newest", "strength"):
            self.assertEqual(retention.allocate(groups, order), [3] * 8 + [4] * 42)
        for bad in ([[]] * 51, [[active] * 9]):
            with self.assertRaises(ValueError):
                retention.allocate(bad)
        with self.assertRaises(ValueError):
            retention.allocate([], "random")

    def test_equal_strength_respects_turn_order_not_unrelated_local_offsets(self):
        groups = [[dict(span=[0, start, start + 1], evidence=[], score=.5)] * 4
                  for start in reversed(range(50))]
        self.assertEqual(retention.allocate(groups, "strength"), [4] * 42 + [3] * 8)
        with patch.object(consensus, "load_models") as load:
            with self.assertRaises(ValueError):
                retention.predict(turns("去"), order="random")
            load.assert_not_called()

    def test_full_slide_gains_one_slot_but_initial_saturation_loses_seven(self):
        groups = [[None] * 8 for _ in range(50)]
        before = retention.allocate(groups[:24])
        after = retention.allocate(groups[:25])
        self.assertEqual(before, [8] * 24)
        self.assertEqual(after, [8] * 17 + [7] * 8)
        for order, difference in (("oldest", 1), ("newest", -1)):
            counts = retention.allocate(groups, order)
            changes = [new - old for new, old in zip(counts[:-1], counts[1:]) if new != old]
            self.assertEqual(changes, [difference])

    def test_absolute_offsets_and_no_demand_or_question_outside_window(self):
        suffix = turns("🍵去", *([DENSE] * 47), "明天去吗？", "🍵去")
        for order in retention.ORDERS:
            expected, _ = retention.predict(suffix, order=order)
            self.assertTrue(any("cross_turn_ellipsis" in item["evidence"] for item in expected
                                if item["span"][0] == 49))
            self.assertFalse(any("cross_turn_ellipsis" in item["evidence"] for item in expected
                                 if item["span"][0] == 0))
            for prefix in (turns("想去吗？"), turns(*([DENSE] * 74)), turns(*(["嗯。"] * 74))):
                dialogue = prefix + suffix
                original = deepcopy(dialogue)
                with patch.object(window, "_pool", wraps=window._pool) as pool:
                    actual, info = retention.predict(dialogue, order=order)
                self.assertEqual(pool.call_count, 50)
                self.assertTrue(all(len(call.args[0]) == 50 for call in pool.call_args_list))
                self.assertEqual(dialogue, original)
                self.assertEqual(info["replayed"], 0)
                self.assertEqual(info["first_turn"], len(prefix))
                self.assertEqual(info["proposed"], len(actual))
                self.assertLessEqual(len(actual), 192)
                self.assertGreater(info["trimmed"], 0)
                for row in actual:
                    validate_span(row["span"], dialogue)
                self.assertEqual(actual, [dict(row, span=[row["span"][0] + len(prefix), *row["span"][1:]])
                                          for row in expected])

    def test_no_admission_pressure_matches_short_route_and_rejects_bad_input(self):
        small = turns("在做什么？", "🔧修车", "嗯。")
        self.assertEqual(retention.predict(small)[0], window.predict(small)[0])
        for bad in ([], turns("\ud800", *(["嗯"] * 50))):
            with self.assertRaises(ContractError):
                retention.predict(bad)
