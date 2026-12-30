"""Evidence must be valid in decoder space, not just in the larger journal."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.integration.shadow import build_shadow
from s90_lanes.joint import api as joint
from .test_api import decode_with, event, result


TURNS = [dict(speaker="user", text="🌿我喜欢小花了。"),
         dict(speaker="user", text="🌿我取消小花。")]
REVISION = dict(type="cancel", confirmed=True, span=[1, 2, 7],
                target=dict(original=[0, 5, 7], mention=[1, 5, 7]))


class TraceTests(TestCase):
    def check_frame(self, frame, valid, turns=TURNS):
        payload = result(frame)
        before = deepcopy(payload)
        response = decode_with(payload, turns=turns)
        self.assertEqual(payload, before)
        errors = response["diagnostics"]["errors"]
        if valid:
            self.assertEqual(errors, {})
            self.assertEqual(response["events"], [frame])
        else:
            self.assertEqual(errors["joint"], "ContractError")
            self.assertFalse(response["consumer_views"]["life"]["events"])
            self.assertFalse(response["consumer_views"]["emotion"]["self_reports"])
        return response

    def test_scope_geometry_and_ownership(self):
        for field in ("negated", "quoted", "hypothetical", "aspect"):
            for spans in (None, [0, 1, 2], [[0, 0, 1]], [[False, 2, 3]], [[0, 4, 4]],
                          [[-1, 2, 4]], [[2, 2, 4]], [[0, 7, 10]], [[1, 2, 3]]):
                with self.subTest(field=field, spans=spans):
                    self.check_frame(event(attribution=dict(evidence={field: spans})), False)

    def test_aspect_must_match_the_actual_cue_and_its_reading(self):
        for reading, spans, valid in (("sentence_final", [[0, 7, 8]], True),
                                      ("previous", [[0, 7, 8]], False),
                                      ("sentence_final", [[0, 3, 5]], False),
                                      ("sentence_final", [], False)):
            with self.subTest(reading=reading, spans=spans):
                claim = dict(cues=dict(aspect=reading), evidence=dict(aspect=spans))
                self.check_frame(event(attribution=claim), valid)

    def test_live_joint_stage_still_requires_an_explicit_aspect_label(self):
        for fields in ({}, {"cues": {}}):
            with self.subTest(fields=fields):
                claim = dict(fields, evidence=dict(aspect=[[0, 7, 8]]))
                self.check_frame(event(attribution=claim), False)

    def test_duplicates_do_not_resolve_a_negative(self):
        turns = [dict(speaker="user", text="🌿我不是不喜欢小花。")]
        frame = event(predicate=[0, 6, 8], arguments=[dict(role="actor", span=[0, 2, 3])])
        for spans, valid in (([[0, 3, 5], [0, 5, 6]], True), ([[0, 5, 6]] * 2, False),
                             ([[0, 2, 3], [0, 3, 5]], False)):
            claim = dict(cues=dict(double_negation=True, negation=["不是", "不"]),
                         reason="double_negation_resolved", evidence=dict(negated=spans))
            response = self.check_frame(dict(frame, attribution=claim), valid, turns)
            self.assertEqual(bool(response["consumer_views"]["life"]["events"]), valid)

    def test_target_must_belong_to_same_owner_later_turn_and_control(self):
        frame = event(revision_provenance=REVISION)
        self.check_frame(frame, True)
        self.check_frame(frame, False, [TURNS[0], dict(TURNS[1], speaker="peer")])
        for change in (dict(span=[0, 2, 7]), dict(span=[1, 2, 5]), dict(confirmed=1),
                       dict(type="unknown"), dict(target=None),
                       dict(target=dict(original=[0, 3, 5], mention=[1, 5, 7])),
                       dict(target=dict(original=[0, 2, 3], mention=[1, 2, 3]))):
            with self.subTest(change=change):
                self.check_frame(event(revision_provenance=dict(REVISION, **change)), False)

    def test_pending_target_can_refer_to_unselected_alternative_but_never_grants(self):
        frame = event(revision_provenance=dict(REVISION, confirmed=False),
                      arguments=[dict(role="actor", span=[0, 2, 3])])
        response = self.check_frame(frame, True)
        self.assertFalse(response["consumer_views"]["life"]["events"])


class ProjectionTests(TestCase):
    def assemble(self, payload):
        rows = [dict(turn, scope="lab", version=1, id=str(index), allow_context=index in (1, 3))
                for index, turn in enumerate([TURNS[1], TURNS[0], *TURNS])]
        with patch.object(joint, "decode", return_value=deepcopy(payload)):
            snap = build_shadow(rows, scope="lab", self_speaker="user", mode="candidate")
        self.assertTrue(snap["healthy"])
        return snap["consumer_views"]

    def test_projection_is_path_specific_even_with_lookalike_extension_fields(self):
        extra = dict(predicate=[2026, 1, 9], span=[0, 2, 3], evidence=dict(aspect=[[1, 2, 3]]))
        claim = dict(cues=dict(aspect="sentence_final"), evidence=dict(aspect=[[0, 7, 8]],
                                                                       custom=[[1, 4, 5]]))
        frame = event(attribution=claim, extension=extra, confidence=.1)
        frame["arguments"][0].update(predicate=frame["predicate"], extension=extra)
        payload = result(frame)
        predicate = [1, 3, 5]
        payload["candidates"] = [dict(predicate=predicate, span=predicate, status="candidate",
                                      confidence=.1, extension=extra)]
        payload["argument_candidates"] = [dict(predicate=predicate, role="theme", span=[0, 5, 7],
                                               extension=extra)]
        views = self.assemble(payload)
        for name, view in views.items():
            for channel in ("events", "self_reports") if name == "emotion" else ("events",):
                mapped, = view[channel]
                self.assertEqual(mapped["predicate"], [1, 3, 5])
                self.assertEqual(mapped["extension"], extra)
                self.assertEqual(mapped["arguments"][0]["extension"], extra)
                self.assertEqual(mapped["arguments"][0]["predicate"], [1, 3, 5])
                self.assertEqual(mapped["attribution"]["evidence"], dict(aspect=[[1, 7, 8]], custom=[[1, 4, 5]]))
                with self.assertRaises(TypeError):
                    mapped["extension"]["span"].clear()
        for channel, expected in (("candidates", [3, 3, 5]), ("argument_candidates", [1, 5, 7])):
            record, = views["attention"][channel]
            self.assertEqual(record["span"], expected)
            self.assertEqual(record["predicate"], [3, 3, 5])
            self.assertEqual(record["extension"], extra)

    def test_source_and_revision_links_use_distinct_live_turns(self):
        frame = event(source_span=[0, 2, 3], revision_provenance=REVISION)
        views = self.assemble(result(frame))
        self.assertEqual(views["life"]["events"], [])
        mapped, = views["core"]["events"]
        self.assertEqual(mapped["source_span"], [1, 2, 3])
        self.assertEqual(mapped["revision_provenance"], dict(type="cancel", confirmed=True,
                         span=[3, 2, 7], target=dict(original=[1, 5, 7], mention=[3, 5, 7])))
