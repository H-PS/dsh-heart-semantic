from unittest import TestCase
from unittest.mock import patch

from scripts import audit_discourse91 as audit
from s90_lanes.integration.report_journal import ReportSession


class AuditProtocol(TestCase):
    def test_frozen_design_and_live_message_contract(self):
        self.assertEqual(len(audit.validate_design()), 64)
        self.assertEqual(len(audit.CASES), 80)
        for kind in audit.FORMS:
            case = next(item for item in audit.CASES if item.form == kind)
            live, after = audit.run_case(ReportSession, "revision", case)
            self.assertIsInstance(live, set)
            if not case.controller:
                self.assertFalse(after)

    def test_origin_slot_and_utf16_not_turn_number_or_substring(self):
        case = next(item for item in audit.CASES if item.form == "mixed")
        action, mood = case.marks[-2:]
        view = dict(healthy=True, authorized=True, sources=[dict(id="other", version=1, speaker=audit.SPEAKER),
                    dict(id=audit.SOURCE, version=1, speaker=audit.SPEAKER)],
                    pas=dict(current=dict(text=case.probe), context=[dict(turn=1, text=case.source)]),
                    consumer_views=dict(life=dict(events=[dict(predicate=[0, action.start, action.end])]),
                                        core=dict(personal_evidence=[dict(predicate=[1, action.start, action.end])]),
                                        emotion=dict(self_reports=[dict(predicate=[1, mood.start, mood.end])])))
        expected = {(audit.CORE, action), (audit.EMOTION, mood)} | {(audit.PAS, mark) for mark in case.marks}
        self.assertEqual(audit.locate(case, view), expected)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            audit.locate(case, dict(view, authorized=False))
        with self.assertRaisesRegex(ValueError, "source_text"):
            audit.locate(case, dict(view, pas=dict(view["pas"], context=[dict(turn=1, text=case.probe)])))

    def test_conditional_pair_uses_intersection_not_marginal_rates(self):
        case = next(item for item in audit.CASES if item.controller and not item.allow)
        anchor = (audit.LIFE, case.marks[0])
        always = {anchor}
        reference = dict(audit.observations(case, always, always, always))
        candidate = dict(audit.observations(case, always, set(), always))
        section = audit.summarize(dict(before=reference, after=candidate), lambda *_: True)[audit.LIFE + "/action"]
        self.assertEqual(section["intrusion"]["paired"]["delta"], -1)
        self.assertEqual(section["reexposure"]["after"]["rate"], 1)
        self.assertIsNone(section["reexposure"]["paired"]["delta"])
        self.assertIsNone(section["persistent"]["after"]["rate"])

    def test_unavailable_arm_excludes_entire_contrast(self):
        with patch.object(audit, "CASES", audit.CASES[:2]), patch.object(
                audit, "run_case", side_effect=[(set(), set()), ValueError("unavailable")]):
            records, health = audit.measure(ReportSession, "revision")
        self.assertEqual(records, {})
        self.assertEqual(health["errors"], {"ValueError": 1})
        self.assertFalse(health["healthy"])
