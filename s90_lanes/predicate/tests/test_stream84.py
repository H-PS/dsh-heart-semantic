from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError, validate_span
from s90_lanes.predicate import consensus, stream, window


def turn(text):
    return dict(text=text, speaker='a')


DENSE = turn('🧳我把雨衣放回柜子，打算骑车去买花。')


class PeriodicBudget(TestCase):
    def test_telescoping_budget_including_large_ordinals_and_bad_indices(self):
        for start in (*range(55), 10**30 + 17):
            slots = [stream.quota(i) for i in range(start, start + 50)]
            self.assertEqual((min(slots), max(slots), sum(slots)), (3, 4, 192))
        for bad in (-1, False, 1.0, '3', None):
            with self.subTest(start=bad), self.assertRaises(ValueError):
                stream.predict([DENSE], start_turn=bad)

    def test_only_admission_order_changes(self):
        pool = [dict(span=[0, i, i+1], score=v) for i, v in enumerate((.45, .25, .8, .9))]
        ranked = [dict(item, evidence=[] if i == 1 else [consensus.ALT], score=.33)
                  for i, item in enumerate(pool)]
        self.assertEqual(stream._select(pool, ranked, 2), [ranked[1], ranked[3]])
        self.assertEqual(stream._select(pool, ranked, 1), [ranked[1]])
        self.assertEqual(stream._select(pool, ranked, 4), ranked)

    def test_stream_suffix_and_batch_agree_without_retired_context(self):
        tail = [turn('🍵去'), *([DENSE, turn('嗯'), turn('我到了。')] * 16), DENSE]
        turns = [turn('一起去吗？')] * 63 + tail
        old = deepcopy(turns)
        live = stream.ProposalWindow()
        for i, entry in enumerate(turns):
            live.append(entry)
            if i in (0, 19, 49, 50, 62, 99, 100, 112):
                self.assertEqual(live.snapshot(), stream.predict(turns[:i + 1]))
        with patch.object(window, '_pool', wraps=window._pool) as pool:
            batch = stream.predict(turns)
            self.assertEqual(pool.call_count, 50)
        self.assertEqual(batch, stream.predict(tail, start_turn=63))
        self.assertEqual(batch, stream.predict([DENSE] * 63 + tail))
        spans = [tuple(validate_span(x['span'], turns)) for x in batch[0]]
        self.assertEqual(sorted(set(spans)), spans)
        self.assertTrue(all(63 <= t <= 112 for t, _, _ in spans))
        self.assertEqual(old, turns)

    def test_no_partial_advance_or_snapshot_aliasing(self):
        live = stream.ProposalWindow(start_turn=13)
        live.append(DENSE)
        before = live.snapshot()
        items, info = live.snapshot()
        items[0]['evidence'].clear()
        items[0]['span'].clear()
        info.clear()
        with self.assertRaises(ContractError):
            live.append(turn('\ud800'))
        with patch.object(window, '_rank', side_effect=ValueError), self.assertRaises(ValueError):
            live.append(DENSE)
        self.assertEqual(live.snapshot(), before)
        for _ in range(50):
            live.append(turn('嗯'))
        items, info = live.snapshot()
        self.assertFalse(items)
        self.assertEqual((info['first_turn'], info['next_turn'], info['trimmed']), (14, 64, 0))
        with self.assertRaises(ContractError):
            stream.predict([turn('\ud800')] + [DENSE] * 50)

    def test_no_rewrites_or_starvation_over_long_dense_stream(self):
        live = stream.ProposalWindow()
        previous = []
        for i in range(115):
            live.append(DENSE)
            items, info = live.snapshot()
            self.assertLessEqual(len(items), 192)
            if i >= 49:
                self.assertEqual(len(items), 192)
            self.assertEqual(items[-1]['span'][0], i)
            self.assertEqual([item for item in previous if item['span'][0] >= info['first_turn']],
                             [item for item in items if item['span'][0] != i])
            previous = items
