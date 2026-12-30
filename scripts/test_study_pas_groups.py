"""Pure group selection controls. No tokenizer package needed."""
import json
from unittest import TestCase

from scripts.study_pas_groups import ARMS, replay, serialize
from scripts.benchmark_pas91 import frontier


class GroupControls(TestCase):
    def test_frontier_keeps_anchor_and_pair_even_if_dropping_them_saves_more(self):
        groups = [{"association": "first"}, {"life": "walk", "mood": "calm"}, {"relationship": "r"},
                  {"memory": "a"}, {"memory": "b"}]
        trials = []

        def cost(raw):
            context = json.loads(raw)["context"]
            self.assertEqual(context[:2], groups[:2])
            trials.append(context)
            return len(context)

        result = frontier(serialize("now", groups), cost, 4)
        self.assertEqual(result, {"trials": 8, "max_history": {"0": 3, "1": 2}})
        self.assertEqual(len(trials), 8)

    def test_frontier_handles_nonmonotone_costs_and_empty_context(self):
        def cost(raw):
            return 1 if len(json.loads(raw)["context"]) % 2 == 0 else 30

        def check(groups):
            return frontier(serialize("🌕", groups), cost, 10)

        self.assertEqual(check([]), {"trials": 1, "max_history": {"0": 0}})
        groups = [{"personality": "p"}, {"relationship": "r"}]
        self.assertEqual(check(groups), {"trials": 4, "max_history": {"0": 0, "2": 0}})
        with self.assertRaises(ValueError):
            check(groups * 6)

    def test_complete_pair_or_none_and_original_survives(self):
        current = '🌏\n "你好"  '
        pair = {'life': '走完小路', 'mood': '稍微轻松了'}
        groups = [pair, {'relationship': '偶尔聊画'}]
        limit = len(serialize(current, [pair])) - 1
        seen = []

        def whole(payload):
            request = json.loads(payload)
            self.assertEqual(request['messages'], [dict(role='user', content=current)])
            self.assertTrue(all(('life' in g) == ('mood' in g) for g in request['context']))
            seen.append(payload)
            return len(payload)

        for arm in ARMS:
            with self.subTest(arm=arm):
                seen.clear()
                result = replay(current, groups, whole, limit, arm)
                self.assertEqual(result['pairs'], 0)
                self.assertEqual(result['profile'], 0 if arm == 'prefix' else 1)
                self.assertEqual(result['calls'], len(seen))
                self.assertLessEqual(result['tokens'], limit)

    def test_different_channels_compete_with_profile_but_do_not_split_pair(self):
        groups = [{'association': 'a'}, {'life': 'b', 'mood': 'c'}, {'relationship': 'd'}, {'memory': 'e'}]

        def costs(payload):
            return 1 + len(json.loads(payload)['context'])

        for arm in ARMS:
            with self.subTest(arm=arm):
                row = replay('z', groups, costs, 4, arm)
                self.assertEqual(row['pairs'], 1)
                self.assertEqual(row['materials'], 4)
                if arm != 'oracle':
                    self.assertEqual(row['both_history'], int(arm in {'history', 'diverse'}))
                else:
                    self.assertEqual(row['calls'], 16)
                    self.assertEqual(row['history'], 2)
