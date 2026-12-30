"""Offline graph invariants, not a semantic validation set."""
from collections import Counter
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from scripts import m3_graph as graph
from scripts.study_m3_105 import ceiling
from scripts.study_link84 import keys


TURNS = [dict(speaker="A", text="我早上在巷口买了烧饼。"), dict(speaker="B", text="好吃吗？"),
         dict(speaker="A", text="有点硬。")]


def manifest(turns):
    return tuple(graph.Source(index, turn["speaker"], 1, graph.digest(turn)["sha256"], "fixture")
                 for index, turn in enumerate(turns))


class GraphTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = graph.replay(TURNS)
        cls.live = manifest(TURNS)
        cls.edge = next(edge for edge in cls.scene.edges if edge.span[0] == 0 and edge.target.source.turn == 1)

    def test_bad_scope_or_source_never_decoded(self):
        for options in (dict(scope="other"), dict(sources=self.live[:-1]), dict(sources=[None, *self.live[1:]])):
            with self.subTest(options=options), patch.object(graph, "_decode") as decode:
                with self.assertRaises(ValueError):
                    graph.replay(TURNS, **options)
                decode.assert_not_called()
        for updates in (dict(scope="other"), dict(visible=False), dict(visible=1), dict(version=True),
                        dict(turn=False), dict(version=0), dict(speaker="B"), dict(fingerprint="stale")):
            with self.subTest(updates=updates), patch.object(graph, "_decode") as decode:
                with self.assertRaises(ValueError):
                    graph.replay(TURNS, sources=(replace(self.live[0], **updates), *self.live[1:]))
                decode.assert_not_called()

    def test_source_flags_checked_before_competition(self):
        origin, target, frame = self.edge.origin, self.edge.target, self.edge.frame
        self.assertIsNone(graph.refusal(origin, target, frame, self.live[:2], set()))
        for modified, reason in ((replace(origin, topic=target.topic + 1), "topic"),
                                 (replace(origin, restricted=True), "attribution"),
                                 (replace(origin, source=replace(origin.source, version=2)), "access_or_version"),
                                 (replace(origin, source=replace(origin.source, visible=False)), "access_or_version"),
                                 (replace(origin, source=replace(origin.source, turn=2)), "clock"),
                                 (replace(origin, frames=(replace(origin.frames[0], negated=True),)), "attribution")):
            self.assertEqual(graph.refusal(modified, target, frame, self.live[:2], set()), reason)
        self.assertEqual(graph.refusal(origin, target, frame, self.live[:2], {0}), "revision")
        self.assertEqual(graph.refusal(origin, target, frame, self.live[:2], {1}), "revision")

    def test_future_edit_does_not_change_prior_edge(self):
        edited = TURNS[:2] + [dict(speaker="A", text="更正，我没买。")]
        result = graph.replay(edited)
        self.assertEqual(tuple(edge for edge in self.scene.edges if edge.target.source.turn == 1),
                         tuple(edge for edge in result.edges if edge.target.source.turn == 1))
        self.assertFalse(any(edge.target.source.turn == 2 for edge in result.edges))

    def test_only_local_roots_with_shared_slot_and_width_limits(self):
        pool = keys(self.scene.parent["argument_candidates"])
        all_keys = set()
        for edge in self.scene.edges:
            self.assertNotIn(edge.key, all_keys)
            all_keys.add(edge.key)
            self.assertEqual(edge.span[0], edge.origin.source.turn)
            self.assertTrue(0 < edge.frame.predicate[0] - edge.span[0] <= 4)
            if edge.introduced:
                self.assertNotIn(edge.key, pool)
                self.assertTrue(any((edge.role, edge.span) in frame.local for frame in edge.origin.frames))
            self.assertNotIn(edge.slot[1], {graph.link._SLOTS[role] for role, _ in edge.frame.local})
        self.assertLessEqual(max(Counter(key[:2] for key in pool | all_keys).values()), 4)
        self.assertEqual(len(all_keys - pool), self.scene.counts["root"])

    def test_horizon_is_four_not_latest_four_matching_speakers(self):
        origin = self.edge.origin
        for distance in (4, 5):
            live = manifest(TURNS[:1] + [dict(speaker="C", text="嗯。") for _ in range(distance - 1)] + TURNS[1:2])
            frame = replace(self.edge.frame, predicate=(distance, 0, 2))
            target = replace(self.edge.target, source=live[-1], frames=(frame,))
            self.assertEqual(graph.refusal(origin, target, frame, live, set()), None if distance == 4 else "clock")

    def test_quoted_root_cannot_be_used_even_if_speaker_repeats(self):
        turns = [dict(speaker="A", text="听说：“我在巷口买了烧饼。”"), *TURNS[1:]]
        scene = graph.replay(turns)
        self.assertFalse(any(edge.span[0] == 0 for edge in scene.edges))

    def test_upper_gate_counts_real_families_and_removals(self):
        edge = next(item for item in self.scene.edges if item.introduced)
        predicate, role, span = edge.key
        event = dict(predicate=predicate, roles={role: span})
        rows = [dict(family=str(index), gold=dict(events=[event])) for index in range(3)]
        scenes = [self.scene] * 3
        bound = ceiling(rows, scenes)
        self.assertEqual(bound["totals"]["viable_new"], 3)
        self.assertTrue(bound["optimistic_history_gate"])
        self.assertFalse(ceiling(rows[:2], scenes[:2])["optimistic_history_gate"])
        removed = replace(self.scene, edges=())
        original = self.scene.parent["triples"]
        truth = next(item for item in original if item["span"][0] < item["predicate"][0])
        rows.append(dict(family="loss", gold=dict(events=[dict(predicate=truth["predicate"],
                                                             roles={truth["role"]: truth["span"]})])))
        loss = ceiling(rows, scenes + [removed])
        self.assertEqual(loss["totals"]["correct_removed"], 1)
        self.assertEqual(loss["totals"]["gain"], 2)
