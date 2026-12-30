"""Recount recorded edges by source text and speaker, independently of model weights."""
from collections import Counter
from hashlib import sha256
from itertools import product
from unittest import TestCase

from scripts import audit_history50 as audit
from scripts import stress_selector49 as stress

BEFORE = 'f406d46d3d3e369c1c98427327677b3f998a4d192f27c8d013a4357e7f31f629'


def slice_utf16(turns, span):
    i, b, e = span
    if not (0 <= i < len(turns) and 0 <= b < e):
        raise ValueError('invalid interval')
    raw = turns[i]['text'].encode('utf-16-le')
    if 2 * e > len(raw):
        raise ValueError('span outside turn')
    return raw[2*b:2*e].decode('utf-16-le')


def recount(document, policy):
    counts = Counter()
    for case in document['cases']:
        turns, _ = stress.scenario(case['length'], case['dense'], case['edit'])
        for p, role, s in case[policy]['history']['gained']:
            if s[0] >= p[0]:
                raise ValueError('nonhistorical addition')
            cross = turns[p[0]]['speaker'] != turns[s[0]]['speaker']
            counts[(slice_utf16(turns, p), role, slice_utf16(turns, s), cross)] += 1
    return counts


class HistoryAudit(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before = audit.load('AUDIT50-before.json', BEFORE)

    def check_report(self, doc):
        self.assertEqual(doc['stress'], audit.STRESS)
        self.assertEqual(doc['slots'], audit.SLOTS)
        self.assertEqual(doc['weights'], audit.load('HISTORY49-slots-dev.json',
                                                    audit.SLOTS)['weights']['active_root'])
        self.assertEqual(doc['generated'], 0)
        self.assertEqual(doc['calls'], 60)
        self.assertEqual(sum(r['calls'] for r in doc['timings'].values()), doc['calls'])
        self.assertEqual(len(doc['cases']), 20)
        self.assertEqual({(r['length'], r['dense'], r['edit']) for r in doc['cases']},
                         set(product((20, 50), (True, False), stress.EDITS)))
        for case in doc['cases']:
            turns, anchors = stress.scenario(case['length'], case['dense'], case['edit'])
            self.assertEqual(audit.digest(turns), case['input'])
            self.assertEqual(set(case['arms']), set(audit.ARMS))
            for row in case['arms'].values():
                self.assertLessEqual(row['max_slot'], 4)
                self.assertLessEqual(row['max_turn'], 8)
                self.assertLessEqual(row['pool'], min(192, 4*len(turns)))
                self.assertEqual(row['silence_events'], 0)
                self.assertEqual(row['attached_life'], 0)
                self.assertEqual(row['attached_eligible'], 0)
                self.assertEqual(set(row['anchors']), set(anchors))
                self.assertEqual(set(row['errors']), {k for k,v in row['anchors'].items() if not v['correct']})
                for name, (p, expected) in anchors.items():
                    claim = row['anchors'][name]
                    self.assertEqual(tuple(claim['span']), p)
                    self.assertEqual(claim['expected'], expected)
                    self.assertEqual(slice_utf16(turns, p), '订' if name == 'order' else '买')
                    self.assertTrue(claim['offered'] and claim['selected'])
                    if expected in ('personal', 'other'):
                        self.assertEqual(claim['correct'], claim['factuality'] == 'asserted' and
                                         claim['life'] == (expected == 'personal'))
                    elif claim['correct']:
                        self.assertEqual(claim['factuality'], 'not_asserted')
                        self.assertFalse(claim['eligible'] or claim['life'])
            for policy, left, right in [('selector', 'types', 'base'), ('transfer', 'base', 'active_root')]:
                start, stop = case['arms'][left], case['arms'][right]
                changes = case[policy]['history']
                self.assertEqual(stop['history'] - start['history'], len(changes['gained']) - len(changes['lost']))
                self.assertEqual(start['anchors'], stop['anchors'])
                self.assertEqual(case[policy]['life'], dict(lost=[], gained=[]))

    def test_pinned_baseline(self):
        self.check_report(self.before)
        original = audit.load('STRESS49-before.json', audit.STRESS)
        for key, digest in original['source_sha256'].items():
            self.assertEqual(self.before['source_sha256'][key], digest)
        for case, old in zip(self.before['cases'], original['cases'], strict=True):
            self.assertEqual(case['input'], old['input_sha256'])
            for name, origin in [('types', 'types'), ('base', 'vote')]:
                self.assertTrue(case['arms'][name]['reproduced'])
                self.assertEqual(case['arms'][name]['output'], old['arms'][origin]['output_sha256'])
                self.assertEqual(case['arms'][name]['anchors'], old['arms'][origin]['observations'])

    def test_baseline_misattribution(self):
        errors = Counter()
        for case in self.before['cases']:
            row = case['arms']['base']
            errors.update((case['edit'], key) for key in row['errors'])
            if case['edit'] == 'correction':
                self.assertTrue(row['anchors']['original']['life'] and row['anchors']['original']['eligible'])
                self.assertEqual(row['errors']['self']['revision']['span'], [case['length']-1, 0, 19])
            if case['edit'] == 'pause':
                for key in ('original', 'replacement'):
                    (_, role, source), = row['errors'][key]['history']
                    self.assertEqual((role,source), ('recipient', [case['length']-5, 3, 5]))
        self.assertEqual(errors, {('pause', 'original'): 4, ('pause', 'replacement'): 4,
                                  ('correction', 'original'): 4, ('correction', 'self'): 4,
                                  ('denied', 'replacement'): 4})

    def test_baseline_gained_edges(self):
        self.assertEqual(recount(self.before, 'selector'),
                         {('下车', 'theme', '照', False): 20, ('见', 'theme', '照', False): 20})
        self.assertEqual(recount(self.before, 'transfer'),
                         {('见', 'actor', '你', True): 25, ('带', 'actor', '我', False): 15,
                          ('正', 'theme', '红茶', False): 4})
        for case in self.before['cases']:
            self.assertEqual(case['transfer']['history']['lost'], [])
            self.assertEqual(case['transfer']['eligible'], dict(lost=[], gained=[]))
            self.assertEqual(case['transfer']['asserted'], dict(lost=[], gained=[]))

    def test_nonhistorical_spans_excluded_and_parent_original_untouched(self):
        row = dict(triples=[dict(predicate=[2, 1, 2], role='actor', span=[i, 0, 1]) for i in (0, 2, 3)])
        self.assertEqual(audit.edges(row), {((2, 1, 2), 'actor', (0, 0, 1))})
        self.assertEqual(len(row['triples']), 3)

    def test_digest_and_surrogate_boundaries(self):
        with self.assertRaises(ValueError):
            audit.load('AUDIT50-before.json', sha256(b'').hexdigest())
        turns = [dict(text='🪭我买了毛笔。')]
        self.assertEqual(slice_utf16(turns, [0, 3, 4]), '买')
        for span in ([0, 1, 2], [0, -1, 2], [0, 2, 100], [-1, 0, 2]):
            with self.assertRaises(ValueError):
                slice_utf16(turns, span)


# Additional cases for the repaired implementation. They do not change the old 20 trajectories.
MARKERS = {
    'amend': ('我更正一下', True),
    'self': ('呃，不对', True),
    'explicit': ('我讲错了', True),
    'correct': ('更正', True),
    'denied': ('我没讲错', False),
    'negative': ('我没更正', False),
    'question': ('你要更正吗？', False),
    'other': ('她更正了时间', False),
    'reported': ('她说“更正一下”', False),
    'plan': ('如果要更正，我会来信', False),
    'add': ('再补一句', False),
    'unclear': ('哪里不对？', False),
}


def independent_cases():
    for length, dense in ((20, False), (50, True)):
        for name, (text, retract) in MARKERS.items():
            prefix, _ = stress.scenario(length, dense, 'addition')
            prefix[-4:] = [dict(speaker='user', text='我买了橘子。'), dict(speaker='other', text='我买了苹果。'),
                           dict(speaker='user', text='嗯。'),
                           dict(speaker='user', text='🫖我买了柿子；' + text + '，我买了葡萄。')]
            expected = {}
            for index, label, last in ((-4, 'prior', False), (-3, 'peer', False),
                                       (-1, 'old', False), (-1, 'new', True)):
                source = prefix[index]['text']
                offset = source.rindex('买') if last else source.index('买')
                start = len(source[:offset].encode('utf-16-le')) // 2
                expected[label] = ([length+index, start, start+1], label == 'old' and retract)
            yield f'{length}/{name}', prefix, expected


def run_independent():
    cases = list(independent_cases())
    origins = audit.sources()
    output = {}
    for key, turns, expected in cases:
        result, _ = stress.call(stress.analyze_dialogue, turns, config=dict(stress.BASE_CONFIG, segment_consensus=True))
        stress.checked_votes(result, True)
        stress.structure(turns, result)
        events = {tuple(e['predicate']): e for e in result['events']}
        life = {tuple(e['predicate']) for e in result['consumer_views']['life']['events']}
        output[key] = {}
        for label, (p, retract) in expected.items():
            e = events.get(tuple(p), {})
            actual = bool(e.get('retracted'))
            output[key][label] = dict(span=p, expect=retract, selected=bool(e), retracted=actual,
                                      life=tuple(p) in life, eligible=e.get('memory_eligible'),
                                      revision=e.get('revision_provenance'), factuality=e.get('factuality'))
    audit.require(audit.sources() == origins, 'source drift')
    return dict(sources=origins, generated=0, cases=audit.digest(cases), calls=len(cases),
                probe=sha256(audit.Path(__file__).read_bytes()).hexdigest(), results=output)
