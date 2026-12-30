"""Shared admission before ranking. Inject only the selected frames."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.integration import association, shadow
from s90_lanes.integration.tests.test_api import event, result
from s90_lanes.integration.tests.test_association import row
from s90_lanes.joint import api as joint


def message(turn, action, parent=None):
    item = row(str(turn), f"我{action}了花茶。", allow_context=True)
    if parent is not None:
        item["reply_to"] = [str(parent), 1]
    return item


def frame(turn, **changes):
    return dict(event(id=str(turn), predicate=[turn, 1, 2], arguments=[
        dict(role="actor", status="asserted", span=[turn, 0, 1]),
        dict(role="theme", status="asserted", span=[turn, 3, 5]),
    ]), **changes)


def echo(turn, **changes):
    return frame(turn, predicate=[turn, 3, 5], arguments=[
        dict(role="actor", status="asserted", span=[turn, 0, 1])
    ], **changes)


class MaterialTests(TestCase):
    def check(self, rows, frames, expected):
        before = deepcopy(rows)
        with patch.object(joint, "decode", return_value=result(*frames)) as decode:
            outputs = association.compare_association(rows, scope="local", self_speaker="A")
            self.assertEqual(decode.call_count, 1)
            snap = shadow.build_shadow(rows, scope="local", self_speaker="A", mode="candidate")
        self.assertTrue(outputs["healthy"] and snap["healthy"])
        self.assertEqual(rows, before)
        self.assertEqual(snap["pas"]["current"]["text"], rows[-1]["text"])
        self.assertEqual(len(snap["consumer_views"]["core"]["events"]), len(frames))
        for arm, output in {**outputs["arms"], "personal": snap["pas"]}.items():
            with self.subTest(arm=arm):
                self.assertEqual([item["turn"] for item in output["context"]], expected)
                self.assertEqual(output["used_utf16"], len(expected) * 6)
        return snap

    def test_any_position_blocked_before_ranking_clean_duplicate_still_allowed(self):
        rows = [message(0, "煮"), message(1, "喝")]
        for turn in (0, 1):
            for change in ({}, dict(revision_provenance=dict(confirmed=True, type="cancel")),
                           dict(revision_provenance=dict(confirmed=False, type="correction")),
                           dict(attribution=dict(claim_source="reported_other")),
                           dict(attribution=dict(cues=dict(aspect="prospective"))),
                           dict(source_span=[1 - turn, 0, 1]), dict(retracted=True)):
                with self.subTest(turn=turn, change=change):
                    self.check(rows, [frame(0), frame(1), echo(turn, **change)], [] if change else [0])

    def test_ancestor_veto_is_transitive_and_local_to_its_branch(self):
        rows = [message(0, "煮"), message(1, "订", 0), message(2, "领", 1),
                message(3, "买"), message(4, "喝")]
        frames = [frame(i) for i in range(len(rows))]
        frames[0]["revision_provenance"] = dict(type="cancel", confirmed=True)
        self.check(rows, frames, [3])
        self.check([*rows[:-1], message(4, "喝", 2)], frames, [])

    def test_nested_aspect_cannot_grant_self_report_or_material(self):
        rows = [message(0, "煮"), message(1, "喝")]
        for aspect in ("offer", "intention", "directive", "prospective", "proposal", "adverbial", "unknown"):
            with self.subTest(aspect=aspect):
                old = frame(0, attribution=dict(cues=dict(aspect=aspect)))
                snap = self.check(rows, [old, frame(1)], [])
                for branch, items in (("life", "events"), ("emotion", "self_reports")):
                    self.assertEqual([e["predicate"][0] for e in snap["consumer_views"][branch][items]], [1])
        for aspect in ("perfective", "previous", "sentence_final"):
            self.check(rows, [frame(0, attribution=dict(cues=dict(aspect=aspect))), frame(1)], [0])

    def test_window_limit_and_clipping_precede_document_frequency(self):
        rows = [message(i, "煮") for i in range(49)] + [message(49, "喝")]
        rows[27] = message(27, "买")
        frames = [frame(i, cancelled=(i not in (27, 49))) for i in range(50)]
        with patch.object(association, "_bigrams", wraps=association._bigrams) as lex:
            self.check(rows, frames, [27])
        self.assertEqual([call.args[0] for call in lex.call_args_list], ["我买了花茶。", "我喝了花茶。"])
