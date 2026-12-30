from copy import deepcopy
from random import Random
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.predicate import api, consensus, window


DENSE = '我把雨衣放回柜子，打算骑车去买花。'


def turns(*texts):
    return [dict(speaker=str(index % 2), text=text) for index, text in enumerate(texts)]


class WindowBudget(TestCase):
    def test_every_sliding_window_has_bounded_supply_and_no_starvation(self):
        rng = Random(83)
        for demands in ([8] * 1000, [0, 8, 8] * 400, [rng.randrange(9) for _ in range(3000)]):
            used = []
            carry = 0
            for index, demand in enumerate(demands):
                count, carry = window.admit(index, demand, carry)
                used.append(count)
                self.assertLessEqual(sum(used[-50:]), 192)
                self.assertTrue(min(demand, 3) <= count <= demand)

    def test_invalid_credit_rejected(self):
        for args in ((-1, 4, 0), (False, 5, 0), (1, -1, 2), (5, 9, 4), (4, 0, 25), (0, 0, 1.5)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                window.admit(*args)

    def test_active_priority_before_score_and_span_order_on_ties(self):
        ranked = [dict(span=[0, index, index + 1], score=score, evidence=evidence)
                  for index, (score, evidence) in enumerate(((.45, [consensus.ALT]), (.35, []), (.35, [])))]
        self.assertEqual(window._keep(ranked, 1), ranked[1:2])
        self.assertEqual(window._keep(ranked, 2), ranked[1:])

    def test_suffix_seeds_retain_questions_without_reemitting_previous_turns(self):
        pair = turns('要一起去吗？', '🍵去')
        model = api._models()
        for score in (model.score_route_a, model.score_route_b, model.score):
            for bad in (-1, True, 3, 1.0):
                with self.subTest(score=score.__name__, bad=bad), self.assertRaises(ValueError):
                    score(pair, start_turn=bad)
            self.assertEqual(score(pair, start_turn=2), [])
        for route in ('a', 'b', 'ensemble'):
            expected = [row for row in model.score(pair, route=route) if row['span'][0] == 1]
            self.assertEqual(model.score(pair, route=route, start_turn=1), expected)
        actual, info = window.predict(pair)
        self.assertEqual(actual, api.predict_consensus_candidates(pair))
        self.assertEqual(info['trimmed'], 0)
        self.assertTrue(any(row['span'] == [1, 2, 3] and 'cross_turn_ellipsis' in row['evidence'] for row in actual))

    def test_prefixes_do_not_change_retained_turns_at_epoch_boundaries(self):
        dialogue = turns(*([DENSE, '嗯', '明天去吗？', '🍵去', DENSE] * 21))
        original = deepcopy(dialogue)
        prior = []
        for size in (5, 20, 49, 50, 51, 56, 99, 100, 101, 105):
            with patch.object(window, '_pool', wraps=window._pool) as pool:
                result, info = window.predict(dialogue[:size])
            first = max(0, size - 50)
            self.assertEqual(info['first_turn'], first)
            self.assertLessEqual(pool.call_count, 99)
            self.assertEqual(pool.call_count, size - first + info['replayed'])
            self.assertLessEqual(len(result), 192)
            spans = [tuple(validate_span(item['span'], dialogue)) for item in result]
            self.assertEqual(spans, sorted(set(spans)))
            self.assertTrue(all(first <= index < size for index, _, _ in spans))
            if prior:
                self.assertEqual([item for item in prior if item['span'][0] >= first],
                                 [item for item in result if item['span'][0] < previous_size])
            prior, previous_size = result, size
        self.assertEqual(dialogue, original)

    def test_invalid_retired_input_is_not_silently_skipped(self):
        with self.assertRaises(ContractError):
            window.predict(turns('\ud800', *(['嗯'] * 101)))
