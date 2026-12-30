"""Regression checks for local modal and negation predicate constraints."""
from unittest import TestCase

from s90_lanes.predicate.api import predict_candidates
from s90_lanes.predicate.features import local_predicate_features


class LocalScopeConstraintTests(TestCase):
    @staticmethod
    def surfaces(text, route):
        rows = predict_candidates([{"speaker": "A", "text": text}], route=route, max_candidates=96)
        return {text[row["span"][1]:row["span"][2]] for row in rows}

    def test_modal_and_negative_heads_do_not_become_compound_events(self):
        cases = (
            ("我不能去。", {"能去"}, {"去"}),
            ("我不会开车。", {"会开"}, {"开车"}),
            ("我不想买票。", {"想", "想买"}, {"买"}),
            ("我不打算修理。", {"打", "打算"}, {"修理"}),
            ("我没有收到信。", {"没有"}, {"收到"}),
            ("他不需要担心。", {"需要"}, {"担心"}),
        )
        for text, blocked, retained in cases:
            for route in ("a", "b", "ensemble", "boundary-integrated"):
                with self.subTest(text=text, route=route):
                    words = self.surfaces(text, route)
                    self.assertTrue(blocked.isdisjoint(words), (text, route, words))
                    if route in ("ensemble", "boundary-integrated"):
                        self.assertTrue(retained & words, (text, route, words))

    def test_standalone_modal_and_light_phrases_remain_available(self):
        for text, word in (("请帮忙。", "帮忙"), ("我想一想。", "想"), ("可以。", "可以")):
            with self.subTest(text=text):
                words = self.surfaces(text, "ensemble")
                self.assertIn(word, words)

    def test_scope_flags_distinguish_negated_event_from_negated_modifier(self):
        cases = (
            ("我不能去。", "能去", True),
            ("我不能去。", "去", False),
            ("我没有收到信。", "没有", True),
            ("我没有收到信。", "收到", False),
            ("我想一想。", "想", False),
        )
        for text, surface, expected in cases:
            start = text.index(surface)
            with self.subTest(text=text, surface=surface):
                flags = local_predicate_features(text, start, start + len(surface))
                self.assertEqual(bool(flags["local_non_event"]), expected)
