from copy import deepcopy
from unittest import TestCase

from scripts import recount_structured_routes as check


class Movement(TestCase):
    def setUp(self):
        p, s = [1, 1, 2], [0, 2, 4]
        self.row = dict(gold=dict(events=[dict(predicate=p, roles=dict(theme=s))]))
        self.out = dict(candidates=[dict(predicate=p)],
                        argument_candidates=[dict(predicate=p, span=s, role="theme")],
                        events=[dict(predicate=p, arguments=[dict(role="theme", span=s)])])

    def test_reconstruct_each_loss_stage_without_triples(self):
        other = deepcopy(self.out)
        for expected, drop in (("hit", None), ("wrong_choice", "arguments"),
                               ("no_argument", "argument_candidates"), ("not_selected", "events"),
                               ("no_candidate", "candidates")):
            if drop == "arguments":
                other["events"][0][drop].clear()
            elif drop:
                other[drop].clear()
            movement = check.movements([self.row], [self.out], [other])
            self.assertEqual(movement["flow"], {"hit>"+expected: 1})
            self.assertEqual(movement["history"], movement["flow"])

    def test_added_empty_event_does_not_imply_a_role(self):
        old = dict(self.out, events=[], argument_candidates=[])
        new = dict(old, events=[dict(predicate=[1, 1, 2], arguments=[])])
        move = check.movements([self.row], [old], [new])
        self.assertEqual(move["added_empty"], 1)
        self.assertEqual(move["flow"], {"not_selected>no_argument": 1})

    def test_destination_and_origin_must_agree_with_record(self):
        from collections import Counter
        move = check.movements([self.row], [self.out], [self.out])
        score = dict(role_misses=Counter(), role_hit=1)
        check.verify_flow(move, score, score)
        for a, b in ((score, dict(score, role_hit=2)), (dict(score, role_hit=0), score)):
            with self.assertRaises(ValueError):
                check.verify_flow(move, a, b)
