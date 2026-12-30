import copy
import json
import unittest
from collections import Counter

from link87.core import valid_span

from .bench import runner
from .data import load, parse
from .infer import check_input
from .metrics import measure, summary


def dialogue(*sentences):
    return [dict(speaker='AB'[index % 2], text=text) for index, text in enumerate(sentences)]


class ContractTests(unittest.TestCase):
    def test_validation(self):
        for invalid in ({}, {'turns': []}, {'turns': dialogue(' ')}, {'turns': dialogue('\ud800')}):
            with self.assertRaises(ValueError):
                check_input(invalid)
        with self.assertRaises(ValueError):
            parse('future chat A:吃饭。 B:小何 | 0:吃饭 1:小何 -')

    def test_causal_spans(self):
        for route in ('A', 'B'):
            model = runner(route)
            for row in load('dev'):
                turns = row['turns']
                original = copy.deepcopy(turns)
                result, _ = model.run(turns)
                self.assertEqual(turns, original)
                self.assertEqual(result, model.run(turns)[0])
                for length in range(1, len(turns)):
                    prefix, _ = model.run(turns[:length])
                    for key in ('events', 'candidates', 'triples'):
                        self.assertEqual(prefix[key], [item for item in result[key] if item['predicate'][0] < length])
                for event in result['events']:
                    self.assertTrue(valid_span(turns, event['predicate']))
                    for span in event['roles'].values():
                        self.assertTrue(valid_span(turns, span))
                        self.assertLessEqual(span[0], event['predicate'][0])
                    roles = event['roles']
                    if 'theme' in roles:
                        self.assertNotEqual(roles['theme'], roles.get('actor', roles.get('experiencer')))

    def test_utf16_and_ellipsis(self):
        turns = dialogue('🎈小池买了花瓶。', '她后来又摔坏了。')
        for route in ('A', 'B'):
            model = runner(route)
            event = model.run(turns)[0]['events'][-1]
            self.assertEqual(event['predicate'], (1, 4, 6))
            self.assertEqual(event['roles'], {'actor': (0, 2, 4), 'theme': (0, 6, 8)})
            self.assertEqual(event['relation']['type'], 'continues')
            echoed = model.run(dialogue('我很开心。', '我也是。'))[0]['events'][-1]
            self.assertEqual((echoed['lemma'], echoed['implicit']), ('开心', True))
            self.assertEqual(echoed['roles']['experiencer'], (1, 0, 1))
            self.assertFalse(echoed['memory_eligible'])

    def test_alias_reset_and_correction(self):
        for route in ('A', 'B'):
            model = runner(route)
            result, _ = model.run(dialogue('小森也叫阿园。', '阿园昨天睡着了。', '她醒来了。'))
            self.assertEqual(len({item['id'] for item in result['entities']}), 1)
            self.assertEqual(result['events'][-1]['roles']['actor'], (1, 0, 2))
            events = model.run(dialogue('小唐买了票。', '不对，是阿曾买的。', '她退了。'))[0]['events']
            self.assertEqual(events[1]['relation']['type'], 'corrects')
            self.assertEqual(events[-1]['roles']['actor'], (1, 4, 6))
            for turns in (dialogue('小甲和小乙都来了。', '他离开了。'),
                          dialogue('小甲来了。', '换个话题。', '他离开了。')):
                final = [event for event in model.run(turns)[0]['events'] if event['predicate'][0] == len(turns) - 1]
                self.assertTrue(final)
                self.assertNotIn('actor', final[0]['roles'])

    def test_attribution_gate(self):
        for route in ('A', 'B'):
            model = runner(route)
            for text, status in [('我没发烧。', 'not_asserted'), ('我可能感冒了。', 'possible'),
                                 ('如果我感冒了呢？', 'not_asserted'), ('我感冒了吗？', 'unknown'),
                                 ('我姐感冒了。', 'asserted'), ('小张说：“有点累。我感冒了。”', 'not_asserted')]:
                event = model.run(dialogue(text))[0]['events'][-1]
                self.assertEqual(event['factuality'], status, text)
                self.assertFalse(event['memory_eligible'], text)
            self.assertTrue(event['quoted'])
            self.assertEqual(event['roles']['experiencer'], (0, 0, 2))
            self.assertTrue(model.run(dialogue('我昨天感冒了。'))[0]['events'][-1]['memory_eligible'])

    def test_metrics_include_missing_and_spurious(self):
        row = parse('metric chat A:阿勇来了。 B:他没买票。 | 买 0:阿勇 票 f=n')
        counts = measure(row, dict(events=[], candidates=[]), {(1, 2, 3): {}})
        self.assertEqual(summary(counts)['history']['breakdown']['no_candidate'], 1)
        self.assertIsNone(summary(counts)['wrong_history'])
        event = copy.deepcopy(row['events'][0])
        event['roles']['actor'] = [0, 0, 1]
        result = dict(events=[event], candidates=[{'predicate': event['predicate']}])
        counts = measure(row, result, {(1, 2, 3): {'actor': [(0, 0, 2)]}})
        scores = summary(Counter(counts))
        self.assertEqual(scores['wrong_history'], 1)
        self.assertEqual(scores['role']['f1'], 0.5)
        self.assertEqual(scores['complete_accuracy'], 0)
        self.assertEqual(scores['negated']['f1'], 1)
        json.dumps(scores, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
