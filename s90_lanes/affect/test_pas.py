"""Exercise PAS through actual versioned sessions, with explicit deterministic test counters."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import Mock, patch

from s90_integrated.schema import ContractError, utf16_length
from s90_lanes.integration import association, shadow
from . import PasSession
from .test_api import observed, turn


def session(**changes):
    options = dict(scope="thread", self_speaker="user", agent="voice", zone="UTC",
                   tokenizer="test-codepoints", count_tokens=len, budget_tokens=1024)
    return PasSession(**dict(options, **changes))


def profile(persona=False, **changes):
    kind = "personality" if persona else "relationship"
    row = dict(scope="thread", agent="voice", audience="user", id=kind, version=1, at_utc=3600,
               origin="personality.published" if persona else "relationship.confirmed",
               evidence_id=kind + "-review", evidence_version=1, expires_utc=5600, allow_context=True,
               text="偏爱简短、温和的措辞。" if persona else "周末常一起聊摄影。")
    return dict(row, **changes)


def withdraw(entry):
    base = {key: entry[key] for key in ("scope", "agent", "audience", "id", "at_utc", "origin")}
    return dict(base, version=entry["version"] + 1, withdrawn=True)


def project(live, rows, *, profiles=None, activities=None, now=5400):
    return live.begin(rows, activities=[] if activities is None else activities,
                      profiles=[] if profiles is None else profiles, now_utc=now)


def rows(*texts):
    return [turn(str(index), text, allow_context=True) for index, text in enumerate(texts)]


class PasAssembly(TestCase):
    def test_immutable_request_whole_history_source_and_single_decode(self):
        messages = rows(*(f"我{verb}了咖啡。" for verb in "买订送拿放取喝"))
        plans = [profile(), profile(True)]
        activities = [observed()]
        before = deepcopy((messages, plans, activities))
        live = session()
        for end in range(1, len(messages)):
            project(live, messages[:end])
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decode:
            out = project(live, messages, profiles=plans, activities=activities)
            self.assertIsNone(project(live, messages, profiles=plans, activities=activities))
            decode.assert_called_once()
        self.assertEqual((messages, plans, activities), before)
        pas = out["pas"]
        self.assertGreater(len(pas["context"]), 3)
        for item, link in zip(pas["context"], out["association"], strict=True):
            self.assertEqual(item["source"], out["sources"][link["earlier"][0]])
            self.assertEqual(item["text"], messages[item["turn"]]["text"])
        packet = pas["packet"]
        self.assertEqual(packet["material_count"], len(pas["context"]) + 4)
        self.assertEqual(packet["tokens"], len(packet["request_json"]))
        self.assertNotIn("evidence_id", packet["request_json"])
        request = json.loads(packet["request_json"])
        self.assertEqual(request["messages"], [dict(role="user", content=messages[-1]["text"])])
        texts = [text for group in request["context"] for text in group.values()]
        self.assertEqual(sum(map(utf16_length, texts)), pas["used_utf16"])
        self.assertEqual(len(texts), len(set(texts)))
        with self.assertRaises(TypeError):
            pas["profiles"]["relationship"]["evidence_version"] = 2

    def test_non_theme_links_and_hidden_target_after_correction(self):
        for first, basis in (("我买了相机。", "reply_instrument"), ("我用相机拍了照片。", "same_method")):
            old, current = rows(first, "我用相机拍了风景。")
            live = session()
            project(live, [old])
            out = project(live, [old, dict(current, reply_to=["0", 1])])
            self.assertEqual(out["association"][0]["basis"], basis)
            self.assertEqual(json.loads(out["pas"]["packet"]["request_json"])["context"], [dict(association=first)])
        start, control, last = rows("我买了咖啡。", "刚才那句我讲错了。", "我喝了咖啡。")
        messages = [start, control, dict(control, text="稍后再说。", version=2), last]
        live = session()
        for end in range(1, len(messages) + 1):
            out = project(live, messages[:end])
        self.assertNotIn(start["text"], out["pas"]["packet"]["request_json"])
        self.assertFalse(out["association"])

    def test_core_overflow_never_truncates_or_consumes_pair(self):
        messages = rows("📝“原句”\n  " + "很长" * 30, "好。")
        live = session(budget_tokens=110)
        over = project(live, messages[:1], activities=[observed()])["pas"]
        self.assertEqual(over["current"]["text"], messages[0]["text"])
        self.assertEqual(over["packet"]["status"], "current_over_budget")
        self.assertIsNone(over["packet"]["request_json"])
        fits = project(live, messages, activities=[observed()])["pas"]
        self.assertIsNotNone(fits["living"])
        self.assertLessEqual(fits["packet"]["tokens"], 110)

    def test_exact_token_boundary_atomic_pair_and_backfill(self):
        one = rows("🙂你好。")
        def cost(payload):
            return 10 + sum(11 if "mood" in group else 3 for group in json.loads(payload)["context"])
        for limit, count, paired in ((10, 0, False), (13, 1, False), (20, 2, False), (21, 2, True), (27, 4, True)):
            live = session(budget_tokens=limit, count_tokens=cost)
            pas = project(live, one, profiles=[profile(), profile(True)], activities=[observed()])["pas"]
            self.assertEqual(bool(pas["living"]), paired)
            self.assertEqual(pas["packet"]["material_count"], count)
            self.assertEqual(pas["packet"]["tokens"], cost(pas["packet"]["request_json"]))
            self.assertLessEqual(pas["packet"]["tokens"], limit)
        for units in (16, 17):
            packed = project(session(budget_utf16=units), one, activities=[observed()])["pas"]
            self.assertEqual(bool(packed["living"]), units == 17)

    def test_normalized_duplicates_and_expired_material_do_not_compete(self):
        plans = [profile(text="　你好！"), profile(True, text="整理好了旧画册")]
        out = project(session(), rows("你好。"), profiles=plans, activities=[observed()])
        self.assertEqual(out["pas"]["packet"]["material_count"], 2)
        self.assertFalse(out["pas"]["profiles"])
        out = project(session(), rows("嗯。"), profiles=[profile(expires_utc=5400), profile(True, allow_context=False)])
        self.assertEqual(out["pas"]["packet"]["material_count"], 0)

    def test_refuse_stale_profile_or_binding_and_keep_withdrawal_after_bad_tail(self):
        first = profile()
        messages = rows("下午好。", "嗯。")
        for change in (dict(origin="relationship.guess"), dict(scope="private"), dict(agent="someone"),
                       dict(audience="someone"), dict(allow_context=1), dict(at_utc=5500), dict(version=True),
                       dict(evidence_version=True), dict(evidence_id=""), dict(extra="text")):
            with self.assertRaises(ContractError):
                project(session(), messages[:1], profiles=[dict(first, **change)])
        live = session()
        project(live, messages[:1], profiles=[first])
        revoked = [first, withdraw(first)]
        with self.assertRaises(ContractError):
            project(live, messages[:1], profiles=[*revoked, None])
        for plans in ([first], [*revoked, dict(first, version=3)], [dict(first, text="晚安。"), revoked[1]]):
            with self.assertRaises(ContractError):
                project(live, messages, profiles=plans)
        out = project(live, messages, profiles=[*revoked, first])
        self.assertFalse(out["pas"]["profiles"])

    def test_evidence_revision_retires_old_use_across_profile_slots(self):
        for persona in (True, False):
            first = profile(persona, evidence_id="shared-review")
            second = profile(not persona, evidence_id="shared-review", evidence_version=2)
            for mode in ("published", "expired", "private", "withdrawn"):
                with self.subTest(persona=persona, mode=mode):
                    counter = Mock(side_effect=len)
                    live = session(count_tokens=counter)
                    messages = rows("早。", "午安。", "晚上好。")
                    project(live, messages[:1], profiles=[first])
                    counter.reset_mock()
                    plans = [first, dict(second, expires_utc=5400 if mode == "expired" else 5600,
                                         allow_context=mode != "private")]
                    if mode == "withdrawn":
                        plans.append(withdraw(second))
                    plans.append(first)
                    out = project(live, messages[:2], profiles=plans)
                    expected = {second["id"]: second} if mode == "published" else {}
                    self.assertEqual(out["pas"]["profiles"], expected)
                    for call in counter.call_args_list:
                        self.assertNotIn(first["text"], call.args[0])
                    new = dict(first, version=2, evidence_version=3, text="新发布的材料。")
                    out = project(live, messages, profiles=[*plans, new])
                    self.assertEqual(out["pas"]["profiles"], {first["id"]: new})

    def test_expired_or_regressed_monotonic_grant_stops_next_trial(self):
        for changed in (10, 4):
            with self.subTest(changed=changed), patch.object(association, "monotonic", return_value=5) as clock:
                def advance(payload):
                    clock.return_value = changed
                    return len(payload)

                counter = Mock(side_effect=advance)
                current = [dict(rows("下午好。")[0], expires_at=10)]
                with self.assertRaises(ContractError):
                    project(session(count_tokens=counter), current, activities=[observed()], profiles=[profile()])
                counter.assert_called_once()

    def test_first_expiry_sample_pins_clock_even_after_a_rejected_delivery(self):
        live_counter = Mock(side_effect=len)
        live = session(count_tokens=live_counter)
        current = [dict(rows("下午好。")[0], expires_at=10)]
        with patch.object(association, "monotonic", side_effect=[10, 9, 9, 9]):
            with self.assertRaisesRegex(ContractError, "clock moved backwards"):
                project(live, current, profiles=[profile()])
            with self.assertRaisesRegex(ContractError, "clock moved backwards"):
                project(live, current, profiles=[profile()])
        with patch.object(association, "monotonic", return_value=10):
            denied = project(live, current, profiles=[profile()])
        self.assertEqual(denied["pas"]["packet"]["status"], "unavailable")
        live_counter.assert_not_called()

    def test_counter_deadline_tracks_decoded_versions_not_all_deliveries(self):
        for mode in ("active", "other", "withdrawn", "edited", "fiction", "private"):
            with self.subTest(mode=mode), patch.object(association, "monotonic", return_value=8) as clock:
                old, new = rows("早。", "现在怎么样？")
                old["expires_at"] = 10
                if mode == "other":
                    old["speaker"] = "guest"
                elif mode == "fiction":
                    old["world"] = "fiction"
                elif mode == "private":
                    old["allow_context"] = False
                journal = [old]
                if mode == "withdrawn":
                    journal.append(dict(scope="thread", speaker="user", id="0", version=2, withdrawn=True))
                elif mode == "edited":
                    journal.append(dict(rows("早安。")[0], version=2))
                counter = Mock(side_effect=len)
                live = session(count_tokens=counter)
                for end in range(1, len(journal)+1):
                    project(live, journal[:end])

                def advance(raw):
                    clock.return_value = 10
                    return len(raw)

                counter.reset_mock()
                counter.side_effect = advance
                journal.append(new)
                if mode == "active":
                    with self.assertRaises(ContractError):
                        project(live, journal, profiles=[profile()])
                    counter.assert_called_once()
                out = project(live, journal, profiles=[profile()])
                self.assertEqual(out["pas"]["profiles"]["relationship"], profile())
                self.assertNotIn("早。", out["pas"]["packet"]["request_json"])

    def test_counter_respects_quote_closure_parent_beyond_fifty_turns(self):
        journal = rows("嗯。", "来信：“", "”", *(["好。"] * 50), "我买了咖啡。", "我喝了咖啡。")
        journal[0]["expires_at"] = 10
        journal[2]["reply_to"] = ["0", 1]
        for peer in journal[3:-2]:
            peer["speaker"] = "guest"
        counter = Mock(side_effect=len)
        live = session(count_tokens=counter)
        with patch.object(association, "monotonic", return_value=8) as clock:
            for end in range(1, len(journal)):
                project(live, journal[:end])

            def advance(raw):
                clock.return_value = 10
                return len(raw)

            counter.reset_mock()
            counter.side_effect = advance
            with self.assertRaises(ContractError):
                project(live, journal, profiles=[profile()])
            counter.assert_called_once()
            out = project(live, journal, profiles=[profile()])
            self.assertFalse(out["pas"]["context"])
            self.assertTrue(any(link["reason"] == "continuity_unknown" for link in out["report_links"]))

    def test_revocation_while_decoding_stops_even_the_first_trial(self):
        counter = Mock(side_effect=len)
        plans = [profile()]
        analyze = shadow.analyze_dialogue

        def revoke(*args, **kwargs):
            plans.append(withdraw(plans[0]))
            return analyze(*args, **kwargs)

        live = session(count_tokens=counter)
        current = rows("下午好。")
        with patch.object(shadow, "analyze_dialogue", side_effect=revoke), self.assertRaises(ContractError):
            project(live, current, profiles=plans)
        counter.assert_not_called()
        self.assertFalse(project(live, current, profiles=plans)["pas"]["profiles"])

    def test_count_revalidation_and_no_access_on_denied_input(self):
        plans = [profile()]
        def revoke(payload):
            if len(plans) == 1:
                plans.append(withdraw(plans[0]))
            return len(payload)
        live = session(count_tokens=revoke)
        current = rows("下午好。")
        with self.assertRaises(ContractError):
            project(live, current, profiles=plans)
        self.assertFalse(project(live, current, profiles=plans)["pas"]["profiles"])
        counter = Mock(side_effect=AssertionError)
        with patch.object(association, "monotonic", return_value=5):
            denied = project(session(count_tokens=counter), [dict(current[0], expires_at=5)], profiles=[profile()])
        self.assertEqual(denied["pas"]["packet"]["status"], "unavailable")
        counter.assert_not_called()
        for invalid in (False, True, 0, -1, 2.5):
            with self.assertRaises(ContractError):
                project(session(count_tokens=Mock(return_value=invalid)), current)
