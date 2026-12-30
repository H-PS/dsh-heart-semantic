"""End-to-end isolation checks for the train-only state-subject intervention."""
import json
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result
from s90_lanes.argument import subject
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint import api as joint


def turns(text):
    return [dict(speaker="user", text=text)]


CONFIG = dict(mode="candidate", state_subjects=True)


class StateRoute(TestCase):
    def test_exact_subject_only_for_target_and_not_personal(self):
        for sentence, span, pred in (
                ("🎨我看见她害怕了。", [0, 5, 6], [0, 6, 8]),
                ("我身旁的同事害怕了。", [0, 0, 6], [0, 6, 8])):
            rows = turns(sentence)
            result = analyze_dialogue(rows, CONFIG)
            validate_result(result, rows)
            info = result["diagnostics"]
            self.assertEqual(info["errors"], {})
            self.assertEqual(info["state_subjects"], subject.state_diagnostics(result["argument_candidates"]))
            self.assertGreater(info["state_subjects"]["rescored"], 0)
            frame, = [e for e in result["events"] if e["predicate"] == pred]
            self.assertEqual([(a["role"], a["span"]) for a in frame["arguments"]], [("experiencer", span)])
            self.assertFalse(frame["memory_eligible"])
            self.assertTrue(frame["unresolved"])
            for module, field in (("life", "events"), ("emotion", "self_reports")):
                self.assertNotIn(pred, [e["predicate"] for e in result["consumer_views"][module][field]])

    def test_direct_experience_preserved_and_report_does_not_grant_it(self):
        for text, expect in (("我害怕了。", True), ("同事转述：我害怕了。", False)):
            result = analyze_dialogue(turns(text), CONFIG)
            for module, field in (("life", "events"), ("emotion", "self_reports")):
                self.assertEqual(bool(result["consumer_views"][module][field]), expect)

    def test_action_frames_unchanged_and_provenance_separate(self):
        rows = turns("我拿走了课本。")
        a = analyze_dialogue(rows, dict(mode="candidate"))
        b = analyze_dialogue(rows, CONFIG)
        self.assertNotIn("state_subjects", a["diagnostics"])
        self.assertEqual(b["diagnostics"]["state_subjects"]["rescored"], 0)
        for key in ("events", "argument_candidates", "triples", "consumer_views"):
            self.assertEqual(a[key], b[key])
        route = "s90-engine-state"
        direct = decode_dialogue(rows, route=route)
        self.assertEqual(direct["events"][0]["provenance"]["route"], route)
        self.assertEqual(direct["diagnostics"]["state_subjects"]["status"], "RUN")
        shadow = decode_dialogue(rows, shadow_routes=[route])
        self.assertEqual(shadow["diagnostics"]["integration"]["shadows"][0]["status"], "RUN")
        self.assertEqual(shadow["events"], decode_dialogue(rows)["events"])

    def test_shadow_reports_counts_only_and_bad_flag_falls_back(self):
        rows = turns("🎨我看见她害怕了。")
        baseline = analyze_dialogue(rows)
        result = analyze_dialogue(rows, dict(CONFIG, mode="shadow"))
        self.assertEqual(result["events"], baseline["events"])
        self.assertEqual(result["consumer_views"], baseline["consumer_views"])
        report = result["diagnostics"]["shadow"]
        self.assertNotIn("害怕", json.dumps(report, ensure_ascii=False))
        self.assertEqual(set(report["state_subjects"]), {"status", "policy", "model_sha256", "rescored"})
        for value in (1, 0, "yes", None):
            result = analyze_dialogue(rows, dict(CONFIG, state_subjects=value))
            self.assertEqual(result["events"], baseline["events"])
            self.assertEqual(result["diagnostics"]["errors"]["config"], "invalid_state_subjects")
        with self.assertRaises(ContractError):
            joint.decode(rows, [], [], state_subjects=True)

    def test_model_mismatch_missing_segments_and_bad_counts_are_not_a_run(self):
        rows = turns("我害怕了。")
        genuine = joint.decode

        def corrupt(*args, **kw):
            result = genuine(*args, **kw)
            result["diagnostics"]["state_subjects"]["rescored"] = True
            return result

        for bad in (patch.object(subject, "STATE_SHA256", "0" * 64),
                    patch("s90_lanes.crossturn.api.resolve", return_value=dict(events=[], entities=[], diagnostics={})),
                    patch.object(joint, "decode", side_effect=corrupt)):
            with bad:
                result = analyze_dialogue(rows, CONFIG)
                self.assertEqual(result["diagnostics"]["state_subjects"], {"status": "NOT_RUN"})
                self.assertTrue(result["diagnostics"]["errors"])
                self.assertFalse(any(e["memory_eligible"] for e in result["events"]))
                self.assertFalse(result["consumer_views"]["life"]["events"])
                self.assertEqual(analyze_dialogue(rows, dict(CONFIG, mode="shadow"))[
                    "diagnostics"]["shadow"]["status"], "FALLBACK")

    def test_long_input_bounded_same_speaker_and_both_interventions(self):
        rows = [dict(speaker=("user", "peer")[i % 2], text="🎈我看见她害怕了。") for i in range(50)]
        saved = deepcopy(rows)
        result = analyze_dialogue(rows, dict(CONFIG, bio_guard=True))
        self.assertEqual(rows, saved)
        self.assertFalse(result["diagnostics"]["errors"])
        self.assertEqual(result["diagnostics"]["bio_guard"]["status"], "RUN")
        marked = [a for a in result["argument_candidates"] if subject.STATE_MARKER in a["evidence"]]
        self.assertGreater(len(marked), 0)
        self.assertLessEqual(len(marked), 8 * len(result["candidates"]))
        for a in marked:
            self.assertEqual(a["predicate"][0], a["span"][0])
            self.assertLessEqual(a["span"][2], a["predicate"][1])
        for e in result["consumer_views"]["emotion"]["self_reports"]:
            self.assertEqual(rows[e["predicate"][0]]["speaker"], "user")
