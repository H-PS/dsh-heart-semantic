"""Synthetic speaker-to-PAS regression. Never transport a request."""
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated import decoder
from s90_integrated.schema import ContractError, utf16_length, validate_result
from s90_lanes.integration import association, shadow
from s90_lanes.predicate import api as predicates

from . import LivingSession
from .contrast import lexical_fixture, run
from .test_api import observed, phase
from .test_pas import profile, project, rows, session


def request(out):
    return json.loads(out["pas"]["packet"]["request_json"])


def recording_counter(trials):
    def count(raw):
        trials.append(json.loads(raw))
        return len(raw)
    return count


class VoiceContrast(TestCase):
    def test_whole_requests_per_delivery(self):
        result = run()
        self.assertEqual(result["decodes"], result["deliveries"])
        self.assertEqual(result["generation_calls"], 0)
        self.assertGreater(result["positive"], 0)
        self.assertGreater(result["expected_memory"], 0)
        for case in result["cases"]:
            with self.subTest(scene=case["scene"], turn=case["turn"]):
                self.assertTrue(case["intact"])
                self.assertFalse(case["stale_trial"])
                self.assertFalse(case["stale"])
                self.assertEqual(bool(case["expected_memory"]), case["recalled"])
                voice, affect = case["voice"], case["affect"]
                if case["expected"]:
                    self.assertEqual(affect["status"], "packed")
                    self.assertEqual(voice, [affect["text"]])
                    self.assertIn(case["expected"], voice[0])
                    self.assertNotRegex(voice[0], "请|工具|调用|应当|必须|提示词")
                    turn, lo, hi = affect["evidence"]["predicate"]
                    self.assertEqual(turn, case["turn"])
                    raw = case["original"].encode("utf-16-le")
                    self.assertEqual(raw[2*lo:2*hi].decode("utf-16-le"), case["expected"])
                else:
                    self.assertEqual(voice, [])
                    self.assertEqual(affect["status"], "unknown")
                    self.assertNotIn("evidence", affect)

    def test_failed_predicate_stage_never_grants_voice(self):
        messages = rows("我害怕大风。")
        with patch.object(predicates, "predict_consensus_candidates", side_effect=ImportError):
            out = project(session(count_tokens=self.fail), messages)
        self.assertFalse(out["healthy"])
        self.assertEqual(out["pas"]["current"]["text"], messages[0]["text"])
        self.assertEqual(out["pas"]["affect"]["status"], "unavailable")
        self.assertIsNone(out["pas"]["packet"]["request_json"])


class VoiceLifecycle(TestCase):
    def setUp(self):
        self.enterContext(lexical_fixture())

    def test_terminal_reversal_inside_theme_never_reaches_a_voice_trial(self):
        for plain, reversal in ((" 🎿我喜欢雪景！\n", " 🎿我喜欢雪景才怪！\n"),
                                ("我喜欢奇才怪人。", "我喜欢奇才怪人才怪  。"),
                                ("我讨厌漫展。", "我讨厌漫展这话不对。"),
                                ("我害怕飞蛾。", "我害怕飞蛾这事是假的。")):
            with self.subTest(reversal=reversal):
                original = rows(plain)[0]
                correction = dict(original, text=reversal, version=2)
                trials = []

                live = session(count_tokens=recording_counter(trials))
                first = project(live, [original])
                self.assertEqual(first["pas"]["affect"]["status"], "packed")
                trials.clear()
                revised = project(live, [original, correction])
                self.assertEqual(revised["pas"]["affect"]["status"], "unknown")
                self.assertEqual(trials, [{"context": [], "messages": [{"role": "user", "content": reversal}]}])
                self.assertEqual(request(revised), trials[0])
                self.assertIsNone(project(live, [original, correction]))
                self.assertEqual(len(trials), 1)

    def test_factual_history_survives_two_opposing_self_reports(self):
        journal = rows("我买了纸灯。", "我喜欢纸灯。", "我讨厌纸灯。", "我看了纸灯。")
        trials = []

        live = session(count_tokens=recording_counter(trials))
        for i, expected in enumerate((None, "喜欢", "讨厌", None)):
            trials.clear()
            out = project(live, journal[:i + 1])
            allowed = [{"memory": journal[0]["text"]}] if i else []
            if expected:
                affect = out["pas"]["affect"]
                self.assertEqual(affect["evidence"]["source"], out["sources"][i])
                self.assertIn(expected, affect["text"])
                allowed.append({"inner_voice": affect["text"]})
            self.assertEqual(request(out)["context"], allowed)
            for trial in trials:
                self.assertEqual(trial["context"], allowed[:len(trial["context"])])
                self.assertEqual(trial["messages"], [{"role": "user", "content": journal[i]["text"]}])

    def test_experiencer_alone_is_not_an_emotion_and_mixed_history_is_atomic(self):
        for earlier, retained in (("我记得木雕。", True), ("我记得木雕。我讨厌木雕。", False)):
            messages = rows(earlier, "我买了木雕。")
            trials = []

            live = session(count_tokens=recording_counter(trials))
            first = project(live, messages[:1])
            self.assertEqual(first["pas"]["affect"]["status"], "unknown")
            trials.clear()
            later = project(live, messages)
            self.assertEqual(request(later)["context"], [{"memory": earlier}] if retained else [])
            self.assertEqual(any(earlier in value for t in trials for group in t["context"]
                                 for value in group.values()), retained)
            self.assertEqual(len(later["association"]), int(retained))

    def test_host_coordinates_and_semantic_source_after_filtered_peer(self):
        peer, current = rows("我讨厌海风。", "  🎐我喜欢海风。\n")
        peer["speaker"] = "guest"
        # Independent check against the frozen route under the same lexical fixture.
        result = decoder.decode_dialogue([current], route=decoder.MODAL_ROUTE)
        frame, = validate_result(result, [current])["events"]
        live = session()
        self.assertIsNone(project(live, [peer]))
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            out = project(live, [peer, current])
            self.assertIsNone(project(live, [peer, current]))
            decode.assert_called_once()
        self.assertIsNone(out["sources"][0])
        affect = out["pas"]["affect"]
        proof = affect["evidence"]
        self.assertEqual(proof, out["consumer_views"]["core"]["personal_evidence"][0])
        self.assertEqual(proof["source"], {"id": "1", "version": 1, "speaker": "user"})
        self.assertEqual(proof["predicate"], [1, *frame["predicate"][1:]])
        self.assertEqual(proof["predicate"], [1, 5, 7])
        self.assertEqual(affect["event_id"], frame["id"])
        self.assertEqual(affect["provenance"], frame["upstream_provenance"])
        self.assertEqual(affect["lifetime"], "current_message_version")
        self.assertEqual(request(out), {"context": [{"inner_voice": affect["text"]}],
                                            "messages": [{"role": "user", "content": current["text"]}]})
        self.assertIsNone(out["pas"]["living"])
        with self.assertRaises(TypeError):
            proof["source"]["version"] = 2

    def test_replacement_withdrawal_and_resume_have_no_pending_voice(self):
        original, later = rows("我害怕烟花。", "我看了烟花。")
        revised = dict(original, version=2, text="我喜欢烟花。")
        live = session()
        before = project(live, [original])
        after = project(live, [original, revised])
        self.assertEqual(after["pas"]["affect"]["evidence"]["source"]["version"], 2)
        self.assertNotEqual(request(before)["context"], request(after)["context"])
        state = live._checkpoint()
        self.assertNotIn("inner_voice", json.dumps(state))
        resumed = session()
        resumed._resume(state, messages=[original, revised], activities=[], profiles=[],
                        now=5400, budget_utf16=256)
        self.assertIsNone(project(resumed, [original, revised]))
        self.assertEqual(request(project(resumed, [original, revised, later]))["context"], [])
        drop = {"scope": "thread", "speaker": "user", "id": "0", "version": 3, "withdrawn": True}
        self.assertIsNone(project(live, [original, revised, drop]))
        with self.assertRaises(ContractError):
            project(live, [original, revised, later])
        self.assertEqual(request(project(live, [original, revised, drop, later]))["context"], [])

    def test_denied_or_unwitnessed_reports_cannot_supply_a_line(self):
        direct = rows("我害怕风铃。")[0]
        private = project(session(), [dict(direct, allow_context=False)])
        self.assertEqual(request(private)["context"], [])
        for parent, permitted in (("我买了风铃。", True), ("我没买风铃。", False)):
            first, reply = rows(parent, direct["text"])
            live = session()
            project(live, [first])
            out = project(live, [first, dict(reply, reply_to=["0", 1])])
            affect = out["pas"]["affect"]
            self.assertEqual(affect["status"] == "packed", permitted)
            if permitted:
                self.assertEqual(affect["evidence"]["dependencies"], [out["sources"][0]])
            else:
                self.assertEqual(request(out)["context"], [])
        quoted = rows("她说：“", "我害怕风铃。")
        live = session()
        project(live, quoted[:1])
        self.assertEqual(request(project(live, quoted))["context"], [])

    def test_voice_budget_is_atomic_and_never_deferred(self):
        messages = rows("我很害怕。", "说起别的事。")
        full = project(session(), messages[:1])["pas"]
        units = utf16_length(full["affect"]["text"])
        cost = len(full["packet"]["request_json"])
        for chars, tokens, fits in ((units, cost, True), (units - 1, cost, False), (units, cost - 1, False)):
            live = session(budget_utf16=chars, budget_tokens=tokens)
            out = project(live, messages[:1])
            pas = out["pas"]
            self.assertEqual(pas["affect"]["status"], "packed" if fits else "omitted")
            self.assertEqual(pas["used_utf16"], units if fits else 0)
            self.assertEqual(pas["packet"]["tokens"], len(pas["packet"]["request_json"]))
            self.assertEqual(len(request(out)["context"]), int(fits))
            self.assertEqual(request(project(live, messages))["context"], [])
        over = project(session(budget_tokens=1), messages[:1])["pas"]
        self.assertEqual(over["affect"]["reason"], "current_over_budget")
        self.assertIsNone(over["packet"]["request_json"])

    def test_expiry_during_voice_trial_aborts_publication(self):
        messages = [dict(rows("我喜欢海浪。")[0], expires_at=8)]
        with patch.object(association, "monotonic", return_value=7) as clock:
            def expire(raw):
                if "inner_voice" in raw:
                    clock.return_value = 8
                return len(raw)

            live = session(count_tokens=expire)
            with self.assertRaisesRegex(ContractError, "grant changed"):
                project(live, messages)
            retry = project(live, messages)
            self.assertIsNone(retry["pas"]["packet"]["request_json"])
            self.assertEqual(retry["pas"]["affect"]["status"], "unavailable")

    def test_assistant_receipt_and_profile_do_not_become_speaker_evidence(self):
        messages = rows("我喜欢海风。", "我担心小岛。")
        live = session()
        first = project(live, messages[:1], activities=[observed()])
        pas = first["pas"]
        self.assertEqual(pas["living"]["source"]["origin"], "life.experienced")
        self.assertEqual(pas["affect"]["origin"], "emotion.self_reports")
        self.assertEqual(pas["affect"]["evidence"]["source"]["speaker"], "user")
        self.assertEqual(pas["packet"]["material_count"], 3)
        second = project(live, messages, activities=[observed(), phase("withdrawn", 2)])
        self.assertIsNone(second["pas"]["living"])
        self.assertIn("担心", second["pas"]["affect"]["text"])
        same = profile(text=pas["affect"]["text"])
        duplicate = project(session(), messages[:1], profiles=[same])
        self.assertEqual(duplicate["pas"]["affect"]["status"], "omitted")
        self.assertEqual(request(duplicate)["context"], [{"relationship": same["text"]}])

    def test_unresolved_new_frame_cannot_revive_the_previous_feeling(self):
        # In this order the joint stage marks 喜欢 unknown under the lexical fixture.
        messages = rows("我担心小岛。", "我喜欢海风。")
        live = session()
        first = project(live, messages[:1])
        self.assertEqual(first["pas"]["affect"]["status"], "packed")
        second = project(live, messages)
        self.assertEqual(second["consumer_views"]["core"]["events"][-1]["status"], "unknown")
        self.assertEqual(second["pas"]["affect"]["status"], "unknown")
        self.assertEqual(request(second)["context"], [])
        self.assertEqual(request(second)["messages"][0]["content"], messages[-1]["text"])

    def test_living_preview_keeps_whole_factual_history_and_aligned_links(self):
        messages = rows("我买了风铃。", "我害怕风铃。", "我听了风铃。")
        live = LivingSession(scope="thread", self_speaker="user", agent="voice", zone="UTC",
                             modal_policy="clausal", ancestor_policy="provenance")
        for end in range(1, len(messages) + 1):
            out = live.begin(messages[:end], activities=[], now_utc=5400)
        self.assertEqual(out["pas"]["context"], [{"turn": 0, "text": messages[0]["text"]}])
        self.assertEqual(out["pas"]["used_utf16"], utf16_length(messages[0]["text"]))
        link, = out["association"]
        self.assertEqual(link["earlier"][0], 0)
        self.assertEqual(link["now"][0], 2)
        self.assertTrue(out["consumer_views"]["emotion"]["self_reports"])
