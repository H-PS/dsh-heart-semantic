"""Contract checks for both proposal studies without evaluation inputs."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import validate_span
from s90_lanes.argument import link, mentions
from scripts import research_mentions22 as learned
from scripts import study_history22 as incremental


def scene(text='🎈𠮷猫', speaker='甲', gap=1):
    turns = [dict(speaker=speaker, text=text)] + [dict(speaker='甲', text='嗯。')] * (gap - 1)
    turns.append(dict(speaker='甲', text='走了。'))
    pool = [dict(span=[gap, 0, 1], score=.8, evidence=[])]
    return turns, pool, [], dict(segments=[0] * len(turns), revisions=[], events=[])


def offers(inputs):
    return [item for item, _ in mentions.examples(*inputs, detector={'bias': 0})]


class Proposals(TestCase):
    def test_utf16_and_tail(self):
        inputs = scene()
        spans = dict(mentions.vectors(*inputs[:3]))
        self.assertEqual(set(spans), {(0, 2, 4), (0, 2, 5), (0, 4, 5)})
        for span in spans:
            validate_span(list(span), inputs[0])
        source = scene('猫' * 200)
        vectors = dict(mentions.vectors(*source[:3]))
        self.assertLessEqual(len(vectors), 64 * 6)
        self.assertGreaterEqual(min(s[1] for s in vectors), 136)
        self.assertLessEqual(max(s[2] - s[1] for s in vectors), 6)
        for cap in (0, True, 5):
            with self.assertRaises(ValueError):
                mentions.mentions(*source[:3], {'bias': 0}, cap)
        self.assertEqual(len(mentions.mentions(*source[:3], {'bias': 0}, 2)[0]), 2)
        with self.assertRaises(ValueError):
            mentions.train_detector([])

    def test_vetoes_apply_to_expansion(self):
        inputs = scene('我')
        self.assertTrue(offers(inputs))
        for blocked in (scene('我', '乙'), scene('“我”'), scene('如果我')):
            self.assertFalse(offers(blocked))
        for update in (dict(revisions=[dict(predicate=[0, 0, 1])]), dict(segments=[0, 1]),
                       dict(events=[dict(predicate=[0, 0, 1], status='rejected')])):
            altered = deepcopy(inputs)
            altered[3].update(update)
            self.assertFalse(offers(altered))
        inputs[0][-1]['text'] = '我走了'
        inputs[1][0]['span'] = [1, 1, 2]
        inputs[2].append(dict(role='actor', span=[1, 0, 1], predicate=[1, 1, 2], confidence=.91, evidence=[]))
        self.assertFalse(any(a['role'] in link._SUBJECT and not a['span'][0] for a in offers(inputs)))

    def test_window_and_alternatives(self):
        inputs = scene(gap=49)
        before = deepcopy(inputs)
        output = offers(inputs)
        self.assertTrue(output)
        self.assertTrue(all(1 <= 49 - item['span'][0] <= link._WINDOW for item in output))
        self.assertEqual(inputs, before)
        self.assertFalse(list(mentions.examples(*inputs, expand=False, detector={'bias': 0})))
        turns, pool, args, _ = scene('我看书')
        pool.insert(0, dict(span=[0, 1, 2], score=.2, evidence=['fusion:alternative']))
        args.append(dict(predicate=[0, 1, 2], role='theme', span=[0, 2, 3], confidence=.95, evidence=[]))
        self.assertEqual(dict(mentions.vectors(turns, pool, args))[(0, 2, 3)]['given'], 0)
        pool[0]['evidence'] = []
        self.assertEqual(dict(mentions.vectors(turns, pool, args))[(0, 2, 3)]['given'], 1)

    def test_incremental_preserves_base(self):
        inputs = scene()
        inputs[2].append(dict(predicate=[1, 0, 1], role='actor', span=[0, 4, 5],
                              confidence=.7, evidence=['given']))
        before = deepcopy(inputs)
        base = list(link.examples(*inputs))
        for source in incremental.SOURCES:
            output = list(incremental.expand(*inputs, source=source, budget=8))
            self.assertEqual(output[:len(base)], base)
            self.assertLessEqual(len(output) - len(base), 8)
            self.assertEqual(len(output), len({learned.key(a) for a, _ in output}))
            for a, v in output[len(base):]:
                self.assertTrue(v['incremental'] and v['history'])
                validate_span(a['span'], inputs[0])
        self.assertEqual(before, inputs)
        for source, budget in [('other', 1), ('mention', True), ('coarse', 25)]:
            with self.assertRaises(ValueError):
                list(incremental.expand(*inputs, source=source, budget=budget))
        inputs[3]['segments'][1] = 1
        self.assertFalse(list(incremental.expand(*inputs, source='ngram', budget=8)))

    def test_scoring_isolation_on_error(self):
        base = link.examples, link.probability
        def fail(*unused):
            self.assertLess(link.probability({'bias': -1}, {}), .5)
            self.assertGreater(link.probability({'bias': -1}, {'incremental': True}), .5)
            raise RuntimeError('stop')
        with patch.object(incremental.slots, 'evaluate', fail), self.assertRaisesRegex(RuntimeError, 'stop'):
            incremental.evaluate([], {}, None, {'bias': 1})
        self.assertEqual(base, (link.examples, link.probability))

    def test_paired_counts_full_edges(self):
        p, s = [1, 0, 1], [0, 2, 4]
        row = dict(gold=dict(events=[dict(predicate=p, roles=dict(actor=s))]))
        def result(role):
            item = dict(predicate=p, role=role, span=s)
            return dict(argument_candidates=[item], triples=[item])
        d = learned.paired([row], [result('actor')], [result('theme')])
        self.assertEqual((d['gained_pool'], d['gained'], d['removed_fp']), (1, 1, 1))
        with self.assertRaises(ValueError):
            learned.paired([row], [], [])
