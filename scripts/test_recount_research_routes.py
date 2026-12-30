from copy import deepcopy
from unittest import TestCase

from scripts import recount_research_routes as study


class OrderOnly(TestCase):
    def setUp(self):
        self.a = dict(events=[dict(predicate=[0, 0, 1], arguments=[dict(role="a"), dict(role="b")])],
                      candidates=[1, 2], argument_candidates=[1, 2], triples=[1, 2])
        self.b = deepcopy(self.a)
        self.b["events"][0]["arguments"].reverse()
        self.b["triples"].reverse()

    def test_permutation_does_not_change_the_original(self):
        self.assertEqual(study.permutations([self.a], [self.b]), dict(dialogues=1, events=1))
        self.assertNotEqual(self.a, self.b)

    def test_added_duplicates_and_factual_changes_are_not_permutations(self):
        for field in ("candidates", "argument_candidates", "events", "triples"):
            other = deepcopy(self.b)
            other[field].append(other[field][0])
            with self.assertRaises(ValueError):
                study.permutations([self.a], [other])
        self.b["events"][0]["source"] = "reported"
        with self.assertRaises(ValueError):
            study.permutations([self.a], [self.b])

    def test_deletion_uses_pooled_counts(self):
        data = {"a": (1, 1, 2, 4, 2), "b": (1, 1, 1, 2, 1)}
        # columns are hit, predicted, control hit, control predicted, gold
        self.assertAlmostEqual(study.omissions(data)["b"], 2/3 - 4/6)
        data["b"] = (1, 1, 0, 2, 1)
        self.assertEqual(study.omissions(data)["a"], 1.)
