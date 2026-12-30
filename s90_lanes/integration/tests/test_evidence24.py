"""Conflicting upstream claims must stay inspectable without granting an experience."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.integration import association, shadow
from s90_lanes.integration.tests.test_api import P, SELF, THEME, decode_with, event, result
from s90_lanes.joint import api as joint


class EvidenceTests(TestCase):
    def check_blocked(self, frame):
        views = decode_with(result(frame))["consumer_views"]
        self.assertEqual(views["core"]["events"], [frame])
        self.assertEqual(views["emotion"]["events"], [frame])
        self.assertFalse(views["life"]["events"])
        self.assertFalse(views["emotion"]["self_reports"])

    def test_selected_role_veto_is_independent_of_confidence_and_role_name(self):
        for role in ("actor", "experiencer", "theme", "time", "location", "cause",
                     "instrument", "recipient", "result"):
            for change in (dict(status="unknown"), dict(status="candidate"), dict(unresolved=True),
                           dict(status="possible"), dict(unresolved=0), dict(status=None)):
                with self.subTest(role=role, change=change):
                    frame = event()
                    arg = frame["arguments"][0 if role in ("actor", "experiencer") else 1]
                    arg.update(role=role, confidence=1., **change)
                    self.check_blocked(frame)
                    views = decode_with(result(frame), {"attention_threshold": 0})["consumer_views"]
                    self.assertEqual(views["attention"]["events"], [frame])

    def test_conflicting_or_damaged_nested_provenance_is_not_a_grant(self):
        for change in (
            dict(revision_provenance=dict(type="correction", confirmed=True)),
            dict(revision_provenance=dict(type="cancel", confirmed=False)),
            dict(revision_provenance=None), dict(attribution=None),
            dict(attribution=dict(claim_source="reported_other")),
            dict(attribution=dict(claim_factuality="not_asserted")),
            dict(attribution=dict(cues="bad")), dict(attribution=dict(evidence=[])),
            dict(attribution=dict(evidence=dict(quoted=[P]))),
            dict(attribution=dict(evidence=dict(hypothetical=[P]))),
            dict(attribution=dict(evidence=dict(negated=[P]))),
            dict(attribution=dict(reason="reported_source")),
            dict(attribution=dict(cues=dict(negation=["不"], double_negation=True))),
            dict(attribution=dict(cues=dict(reporting=["介绍"]))),
            dict(attribution=dict(cues=dict(plan=["打算"]))),
            dict(attribution=dict(cues=dict(question=True))),
        ):
            with self.subTest(change=change):
                self.check_blocked(event(**change))

    def test_resolved_double_negation_and_legacy_optional_fields(self):
        for claim in ({}, dict(claim_source="speaker", claim_factuality="asserted",
                               cues=dict(negation=["不是", "不"], double_negation=True),
                               reason="double_negation_resolved")):
            views = decode_with(result(event(attribution=claim)))["consumer_views"]
            report, = views["emotion"]["self_reports"]
            self.assertIs(report, views["life"]["events"][0])
            self.assertIs(report, views["emotion"]["events"][0])
            with self.assertRaises(TypeError):
                report["arguments"].clear()
            with self.assertRaises(TypeError):
                views["emotion"]["self_reports"].pop()

    def test_reflexive_pronoun_is_not_a_speaker_anchor(self):
        for text, anchor, expected in (("她觉得自己喜欢木雕", "自己", False),
                                       ("我自己喜欢木雕", "我自己", True),
                                       ("本人喜欢木雕", "本人", True)):
            start = text.index("喜欢")
            frame = event(predicate=[0, start, start + 2], arguments=[
                dict(role="experiencer", span=[0, start - len(anchor), start])])
            views = decode_with(result(frame), turns=[dict(speaker="user", text=text)])["consumer_views"]
            self.assertEqual(bool(views["life"]["events"]), expected)
            self.assertEqual(bool(views["emotion"]["self_reports"]), expected)

    def test_future_role_and_contradictory_speaker_are_never_self_reports(self):
        for fields in (dict(span=[1, 3, 5]), dict(speaker="peer"), dict(retracted=True)):
            frame = event()
            frame["arguments"][1].update(fields)
            self.check_blocked(frame)


def history():
    return [dict(id=str(i), speaker="user", version=1, scope="local", allow_context=True, text=text)
            for i, text in enumerate(("🎈我喜欢小花。", "我买了小花。"))]


def injected(**fields):
    old = event(**fields)
    current = event(predicate=[1, 1, 2], kind="action", arguments=[
        dict(role="actor", span=[1, 0, 1]), dict(role="theme", span=[1, 3, 5])])
    for frame in (old, current):
        for arg in frame["arguments"]:
            arg["status"] = "asserted"
    return result(old, current)


class WholeTurnTests(TestCase):
    def assemble(self, payload):
        with patch.object(joint, "decode", return_value=deepcopy(payload)):
            response = shadow.build_shadow(history(), scope="local", self_speaker="user", mode="candidate")
        self.assertTrue(response["healthy"])
        self.assertEqual(response["pas"]["current"]["text"], history()[-1]["text"])
        return response

    def test_revision_and_source_conflicts_deny_the_whole_material(self):
        self.assertEqual(self.assemble(injected())["pas"]["used_utf16"], 8)
        for fields in (dict(revision_provenance=dict(type="cancel", confirmed=True, span=[1, 1, 2])),
                       dict(attribution=dict(claim_source="reported")),
                       dict(attribution=dict(claim_factuality="unknown"))):
            payload = injected(**fields)
            response = self.assemble(payload)
            self.assertFalse(response["pas"]["context"])
            self.assertFalse(response["association"])
            with patch.object(joint, "decode", return_value=deepcopy(payload)):
                arms = association.compare_association(history(), scope="local", self_speaker="user")["arms"]
            self.assertFalse(any(a["context"] for a in arms.values()))

    def test_an_object_repeated_as_predicate_cannot_launder_a_veto(self):
        for fields in ({}, dict(revision_provenance=dict(type="cancel", confirmed=True)),
                       dict(attribution=dict(claim_source="quoted_other")),
                       dict(attribution=dict(cues=dict(hypothesis=["假如"]))),
                       dict(memory_eligible=False), dict(subject_is_self=False)):
            payload = injected()
            echo = event(predicate=THEME, arguments=[dict(role="experiencer", span=SELF, status="asserted")],
                         **fields)
            payload["events"].append(echo)
            with self.subTest(fields=fields):
                response = self.assemble(payload)
                views = response["consumer_views"]
                self.assertEqual(len(views["core"]["events"]), 3)
                self.assertEqual([e["predicate"] for e in views["emotion"]["self_reports"]], [P])
                self.assertEqual([e["predicate"] for e in views["life"]["events"]], [P, [1, 1, 2]])
                self.assertEqual(bool(response["pas"]["context"]), not fields)
