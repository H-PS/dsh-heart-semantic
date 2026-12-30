"""Keep the baseline projection intact when the evidence cannot authorize a claim."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration import analyze_dialogue, eligibility, predict, project_decoded, proposition
from .test_api import lanes
from .test_history import dialogue


class DefaultSourceFallback(TestCase):
    def test_reports_and_repairs_leave_the_default_b_projection_unchanged(self):
        for turns in (dialogue("🌿小陈买了花瓶。", "他说自己没买茶。"),
                      dialogue("小李说：", "我买了花瓶。", "上一句是小许说的。"),
                      dialogue("我买了花瓶。", "说错了，是相机。", "我把它放在桌上。")):
            with self.subTest(turns=turns):
                original = deepcopy(turns)
                expected = decode_dialogue(turns, route="external_b")
                for event in expected["events"]:
                    event.setdefault("memory_eligible", False)
                    event.setdefault("unresolved", event["status"] == "unknown")
                self.assertTrue(expected["events"])
                self.assertFalse(any(e["memory_eligible"] for e in predict(turns)["events"]))
                for config in (None, {"mode": "bad"}, {"mode": "shadow"}):
                    with lanes(), patch("s90_integrated.decoder.decode_dialogue", wraps=decode_dialogue) as backend, \
                            patch.object(proposition, "_project", side_effect=AssertionError("extra projection")):
                        out = analyze_dialogue(turns, config)
                        backend.assert_called_once_with(turns)
                    self.assertEqual(out["diagnostics"]["selected"], "s90_integrated")
                    self.assertEqual(project(out), project(expected))
                    self.assertEqual(out["consumer_views"]["core"]["events"], expected["events"])
                    self.assertFalse(out["consumer_views"]["life"]["events"])
                    self.assertEqual(turns, original)
                    check_projection(project(out))

    def test_conflicting_grant_is_blocked_before_defaulting_or_building_views(self):
        turns = dialogue("我买了花瓶。", "我买了茶壶。")
        baseline = decode_dialogue(turns, route="s90-engine")
        baseline.pop("consumer_views")
        self.assertEqual([e["memory_eligible"] for e in baseline["events"]], [True, True])
        for change in ("missing_resolution", "historical_role", "role_link", "contradictory_claim",
                       "source_span", "reporter_mention", "ambiguous_source", "alternatives", "support",
                       "stale_target", "other_subject", "unconfirmed_quote"):
            with self.subTest(change=change):
                raw = deepcopy(baseline)
                event = raw["events"][1]
                if change == "missing_resolution":
                    event.pop("unresolved")
                elif change == "historical_role":
                    arg = next(a for a in event["arguments"] if a["role"] == "theme")
                    arg["span"] = [0, 3, 5]
                    for a in raw["triples"]:
                        if a["predicate"] == event["predicate"] and a["role"] == "theme":
                            a["span"] = arg["span"]
                elif change == "role_link":
                    event["arguments"][0]["antecedent"] = dict(span=[0, 0, 1])
                elif change == "contradictory_claim":
                    event["attribution"]["claim_source"] = "reported_other"
                elif change == "support":
                    event["support"] = dict(sources=[dict(span=[0, 0, 1])])
                elif change == "stale_target":
                    event["support"] = dict(target=[0, 1, 2])
                elif change == "other_subject":
                    event["support"] = dict(subject=dict(span=[0, 0, 1], relation="other"))
                elif change == "unconfirmed_quote":
                    event["quoted"] = None
                elif change == "alternatives":
                    event["alternatives"] = [dict(span=[0, 0, 1])]
                else:
                    event[change] = True if change == "ambiguous_source" else [0, 0, 1]
                expected = project(raw)
                expected["events"][1]["memory_eligible"] = False
                with patch("s90_integrated.decoder.decode_dialogue", return_value=deepcopy(raw)) as backend:
                    out = analyze_dialogue(turns, {"self_speaker": "A"})
                    backend.assert_called_once_with(turns)
                self.assertEqual([e["memory_eligible"] for e in out["events"]], [True, False])
                self.assertEqual(project(out), expected)
                self.assertEqual(out["diagnostics"]["memory_eligible_events"], 1)
                self.assertEqual(out["consumer_views"]["core"]["events"], out["events"])
                self.assertEqual(out["consumer_views"]["life"]["events"], out["events"][:1])
                projected = project_decoded(turns, raw)
                self.assertEqual([e["memory_eligible"] for e in projected["events"]], [True, False])
                self.assertEqual(projected["diagnostics"]["memory_eligible_events"], 1)

    def test_unavailable_credit_review_keeps_the_decoded_roles_and_denies_permission(self):
        turns = dialogue("我买了花瓶。", "小李说我买了茶。")
        raw = decode_dialogue(turns, route="s90-engine")
        raw.pop("consumer_views")
        self.assertTrue(raw["events"][0]["memory_eligible"])
        self.assertTrue(any("source_span" in e for e in raw["events"]))
        expected = project(raw)
        for event in expected["events"]:
            event["memory_eligible"] = False
        with patch("s90_integrated.decoder.decode_dialogue", return_value=raw) as backend, \
                patch.object(eligibility, "_baseline_reports", side_effect=RuntimeError("private detail")):
            out = analyze_dialogue(turns, {"self_speaker": "A"})
        backend.assert_called_once_with(turns)
        self.assertEqual(project(out), expected)
        self.assertEqual(out["diagnostics"]["selected"], "s90_integrated")
        self.assertEqual(out["diagnostics"]["errors"], {"eligibility": "RuntimeError"})
        self.assertEqual(out["diagnostics"]["memory_eligible_events"], 0)
        self.assertFalse(out["consumer_views"]["life"]["events"])

    def test_cross_turn_credit_withholds_only_the_attributed_delivery(self):
        for heading, lines, expected in (
                (0, ("小陈说：", "我买了花瓶。", "我买了茶壶。"), [False, True]),
                (1, ("我买了花瓶。", "上一句是小陈说的。", "我买了茶壶。"), [False, True])):
            for speaker in ("A", "B"):
                with self.subTest(lines=lines, speaker=speaker):
                    turns = dialogue(*lines)
                    turns[heading]["speaker"] = speaker
                    raw = decode_dialogue(turns, route="s90-engine")
                    raw.pop("consumer_views")
                    raw["events"] = [e for e in raw["events"] if e["predicate"][0] != heading]
                    raw["triples"] = [a for a in raw["triples"] if a["predicate"][0] != heading]
                    self.assertEqual([e["memory_eligible"] for e in raw["events"]], [True, True])
                    with patch("s90_integrated.decoder.decode_dialogue", return_value=raw):
                        out = analyze_dialogue(turns, {"self_speaker": "A"})
                    grants = expected if speaker == "A" else [True, True]
                    self.assertEqual([e["memory_eligible"] for e in out["events"]], grants)
                    self.assertEqual(len(out["consumer_views"]["life"]["events"]), sum(grants))
