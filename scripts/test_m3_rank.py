from dataclasses import replace
from unittest import TestCase

from scripts.m3_graph import replay
from scripts.m3_rank import choices, features, fit, posterior, project
from scripts.study_link84 import history, indexed, keys
from scripts.study_supply93 import digest
from scripts.test_m3_graph import TURNS


class RankTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = replay(TURNS)

    def test_history_without_state_does_not_read_frame_relations(self):
        edge = self.scene.edges[0]
        changed = replace(edge, origin=replace(edge.origin, frames=()))
        self.assertEqual(features(TURNS, edge, "flat"), features(TURNS, changed, "flat"))
        self.assertNotEqual(features(TURNS, edge, "graph"), features(TURNS, changed, "graph"))

    def test_null_wins_ties_and_bounds_extremes(self):
        self.assertEqual(posterior([]), (1., []))
        self.assertEqual(posterior([0.]), (.5, [.5]))
        self.assertEqual(posterior([1000., -1000.]), (0., [1., 0.]))
        projected, counts = project(TURNS, self.scene, "graph", {"bias": 0.})
        self.assertFalse(history(keys(projected["triples"])))
        self.assertGreater(counts["null"], 0)
        self.assertEqual(counts["selected"], 0)

    def test_joint_competition_shares_actor_and_experiencer(self):
        first = next(edge for edge in self.scene.edges if edge.role == "actor")
        other = replace(first, role="experiencer")
        scores, counts = choices(TURNS, [first, other], "flat", {"bias": 3.})
        self.assertEqual(counts["divided"], 1)
        self.assertLess(max(scores.values()), .5)
        overlap = replace(first, role="theme")
        modified = replace(self.scene, edges=(first, overlap))
        output, counts = project(TURNS, modified, "graph", {"bias": 2.})
        self.assertEqual(counts["majority"], 2)
        self.assertEqual(len(history(keys(output["triples"]))), 1)

    def test_projection_never_promotes_claims_or_mutates_parent(self):
        parent = self.scene.parent
        before = digest(parent)
        for arm, weights in (("local", None), ("guard", None), ("graph", {"bias": 3.})):
            output, _ = project(TURNS, self.scene, arm, weights)
            original = keys(parent["triples"])
            actual = keys(output["triples"])
            self.assertEqual(actual - history(actual), original - history(original))
            self.assertTrue(actual <= keys(output["argument_candidates"]))
            if arm == "guard":
                self.assertTrue(actual <= original)
            for pred in {item[0] for item in original ^ actual}:
                changed = indexed(output["events"])[pred]
                self.assertTrue(changed["unresolved"])
                self.assertFalse(changed["memory_eligible"])
                self.assertEqual(changed["status"], "unknown")
                self.assertEqual(changed["source"], indexed(parent["events"])[pred]["source"])
        self.assertEqual(before, digest(parent))

    def test_graph_bound_before_fit_or_projection(self):
        other = [{**TURNS[0], "speaker": "C"}, *TURNS[1:]]
        with self.assertRaisesRegex(ValueError, "wrong transcript"):
            project(other, self.scene, "local")
        with self.assertRaisesRegex(ValueError, "wrong transcript"):
            fit([dict(turns=other)], [self.scene], "graph")
        with self.assertRaises(ValueError):
            project(TURNS, self.scene, "graph")
