"""Synthetic contrasts. Every predicate and argument comes from a real decoder run."""
from copy import deepcopy
from unittest import TestCase

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, utf16_length, validate_result, validate_span
from s90_lanes.integration import proposition


def dialogue(*lines):
    return [dict(speaker="A", text=line) for line in lines]


def locate(turns, word, t=0, occurrence=0):
    text = turns[t]["text"]
    offset = -1
    for _ in range(occurrence + 1):
        offset = text.index(word, offset + 1)
    start = utf16_length(text[:offset])
    return [t, start, start + utf16_length(word)]


def frame(turns, word, t=0, occurrence=0):
    target = locate(turns, word, t, occurrence)
    event, = [e for e in proposition.decode(turns)["events"] if e["predicate"] == target]
    return event


class LocalEvidence(TestCase):
    def test_speech_verb_before_a_future_day_remains_a_report_with_separate_polarity(self):
        for day in ("明天", "明早", "明晚", "明年"):
            turns = dialogue(f"🌱小陈说{day}要买花。")
            event = frame(turns, "买")
            self.assertEqual(event["source"], "reported", day)
            self.assertEqual(event["source_span"], locate(turns, "小陈"))
            self.assertEqual(event["support"]["evidence"]["quoted"], [locate(turns, "说")])
            self.assertEqual(event["support"]["modality"], "planned")
            self.assertEqual(event["support"]["stance"], "attributed")
            self.assertEqual(event["factuality"], "not_asserted")
        for text, source_negated in (("小陈没说明天要买花。", True), ("小陈说明天不买花。", False)):
            turns = dialogue(text)
            event = frame(turns, "买")
            source, = event["support"]["sources"]
            self.assertEqual(source["polarity"], "negative" if source_negated else "positive")
            self.assertIs(event["negated"], not source_negated)
            self.assertEqual(event.get("source_span"), None if source_negated else locate(turns, "小陈"))
        turns = dialogue("🌿小李说明天我买花。")
        self.assertEqual(frame(turns, "买")["support"]["subject"]["span"], locate(turns, "我"))

    def test_explanation_nouns_and_new_clauses_do_not_open_a_report(self):
        for text, verb in (("我说明书放在桌上了。", "放在"), ("小陈说明白了要买花。", "买"),
                           ("这说明天才也会失败。", "失败"), ("小李说明天，后来我买了花。", "买")):
            event = frame(dialogue(text), verb)
            self.assertFalse(event["quoted"], text)
            self.assertNotIn("source_span", event)

    def test_timed_intention_is_embedded_in_a_report_not_an_accomplishment(self):
        turns = dialogue("🍃小陈说今晚要照顾孩子。")
        event = frame(turns, "照顾")
        self.assertEqual(event["support"]["modality"], "planned")
        self.assertEqual(event["support"]["evidence"]["schedule"], [locate(turns, "今晚"), locate(turns, "要")])
        self.assertEqual(event["status"], "not_asserted")
        self.assertFalse(event["memory_eligible"])
        for text, verb in (("小李说今晚要下雨。", "下雨"), ("小李说今晚要买花吗？", "买"),
                           ("小李说昨天要买花。", "买"), ("小李说今晚买了花。", "买"),
                           ("小李说如果今晚要买花。", "买"), ("小李说今晚要我买花。", "买")):
            self.assertNotIn("schedule", frame(dialogue(text), verb)["support"]["evidence"], text)

    def test_future_request_differs_from_a_plan_or_a_completed_report(self):
        turns = dialogue("🌿让他明天寄给公司吧。")
        request = frame(turns, "寄")
        self.assertEqual(request["status"], "not_asserted")
        self.assertEqual(request["support"]["evidence"]["directive"], [locate(turns, "让他"), locate(turns, "吧")])
        self.assertEqual(frame(dialogue("我明天寄给公司。"), "寄")["status"], "possible")
        self.assertEqual(frame(dialogue("小李让他寄了快递。"), "寄")["status"], "asserted")

    def test_completed_clause_survives_a_following_request_and_keeps_its_own_subject(self):
        for text, verb in (("快递到了，你帮忙取一下。", "到"), ("包裹到了，请你收一下。", "到"),
                           ("小梁拒绝了加班请求。", "拒绝"), ("🌿体育老师帮我找到了。", "找到")):
            turns = dialogue(text)
            target = frame(turns, verb)
            self.assertEqual(target["status"], "asserted", text)
            self.assertEqual(target["support"]["stance"], "affirmed")
            self.assertFalse(target["memory_eligible"])
        self.assertEqual(target["support"]["subject"]["span"], locate(turns, "体育老师"))
        self.assertEqual(target["support"]["evidence"]["beneficiary"], [locate(turns, "我")])
        for text in ("同事帮我找到了吗？", "如果同事帮我找到了，我就放心了。", "听说同事帮我找到了。",
                     "同事可能帮我找到了。", "同事没帮我找到。", "同事明天帮我找到。"):
            self.assertNotEqual(frame(dialogue(text), "找到")["status"], "asserted", text)
        self.assertNotEqual(frame(dialogue("快去取快递。"), "取")["status"], "asserted")

    def test_question_about_an_object_presupposes_only_its_bounded_relative_clause(self):
        turns = dialogue("🌿妈妈买的花瓶呢？")
        event = frame(turns, "买")
        self.assertEqual(event["status"], "asserted")
        self.assertEqual(event["support"]["evidence"]["relative"], [locate(turns, "的"), locate(turns, "花瓶")])
        for question in ("妈妈买了花瓶吗？", "妈妈打算买的花瓶呢？", "妈妈没买的花瓶呢？",
                         "妈妈买的花瓶坏了吗？", "如果妈妈买的花瓶呢？"):
            self.assertNotEqual(frame(dialogue(question), "买")["status"], "asserted", question)

    def test_event_subject_is_not_always_the_clause_initial_person(self):
        for text, action, name, relation in (
            ("我让小吴买了相机。", "买", "小吴", "other"),
            ("小吴让我买了相机。", "买", "我", "self"),
            ("我请他写了便条。", "写", "他", "other"),
            ("我被小吴送到医院。", "送到", "小吴", "other"),
            ("我帮小芸买了咖啡。", "买", "我", "self"),
            ("小吴替我写了信。", "写", "小吴", "other"),
            ("我给小吴写了信。", "写", "我", "self"),
            ("我同事买了花瓶。", "买", "我同事", "other"),
            ("小吴说：“我让小谢买了花。”", "买", "小谢", "other"),
        ):
            with self.subTest(text=text):
                turns = dialogue(text)
                subject = frame(turns, action)["support"]["subject"]
                self.assertEqual(subject["span"], locate(turns, name))
                self.assertEqual(subject["relation"], relation)

    def test_positive_resumption_requires_a_local_subject_and_completion(self):
        for text in ("小唐说他没借伞，但我买了车票。", "我看了小说，我买了车票。"):
            turns = dialogue(text)
            event = frame(turns, "买")
            self.assertEqual(event["status"], "asserted")
            self.assertEqual(event["support"]["stance"], "affirmed")
            self.assertFalse(event["memory_eligible"])
        for text in ("小唐说：他没借伞，我买了车票。", "小唐说他没借伞，但我买了车票吗？",
                     "小唐说他没借伞，但我可能买了车票。"):
            self.assertNotEqual(frame(dialogue(text), "买")["status"], "asserted")

    def test_quote_scope_survives_local_window_and_contrast(self):
        for body in ("🌿" * 110 + "我买了车票。”", "他借了相机，但我买了车票。",
                     "\n" + "🎐" * 110 + "\n我买了车票。”"):
            turns = dialogue("小唐说：“" + body)
            event = frame(turns, "买")
            self.assertEqual(event.get("source_span"), locate(turns, "小唐"))
            self.assertEqual(event["support"]["subject"]["relation"], "other")
            self.assertEqual(event["support"]["sources"][0]["opening"], locate(turns, "“"))

    def test_negated_intention_can_itself_contain_a_negative_action(self):
        turns = dialogue("我不打算不买花瓶。")
        support = frame(turns, "买")["support"]
        self.assertEqual(support["stance"], "unknown")
        self.assertEqual(support["polarity"], "negative")
        self.assertEqual(support["evidence"]["operator_negation"], [locate(turns, "不")])
        self.assertEqual(support["evidence"]["negated"], [locate(turns, "不", occurrence=1)])
        turns = dialogue("小唐打算说我买了车票。")
        event = frame(turns, "买")
        self.assertNotIn("source_span", event)
        self.assertEqual(event["support"]["stance"], "unknown")
        self.assertNotEqual(event["support"]["modality"], "planned")
        self.assertEqual(event["support"]["sources"][0]["plan"], [locate(turns, "打算")])

    def test_same_action_different_subject_and_voice(self):
        for text, subject, reporter, kind in (
            ("我买了花瓶。", "self", None, None),
            ("她买了花瓶。", "other", None, None),
            ("🌱小岑说我买了花瓶。", "self", "小岑", "indirect"),
            ("🌱小岑说：“我买了花瓶。”", "other", "小岑", "direct"),
            ("小岑的原话是：“我买了花瓶。”", "other", "小岑", "direct"),
            ("小岑的留言：我买了花瓶。", "other", "小岑", "record"),
            ("“我买了花瓶。”小岑说。", "other", "小岑", "direct"),
            ("我对小岑说：“我买了花瓶。”", "self", "我", "direct"),
            ("“我买了花瓶。”", "unknown", None, "direct"),
            ("听说我买了花瓶。", "self", None, "indirect"),
            ("买了花瓶。", "unknown", None, None),
        ):
            with self.subTest(text=text):
                turns = dialogue(text)
                event = frame(turns, "买")
                support = event["support"]
                self.assertEqual(support["target"], locate(turns, "买"))
                self.assertEqual(support["subject"]["relation"], subject)
                self.assertEqual(event["source"], "reported" if kind else "speaker")
                self.assertIs(event["quoted"], bool(kind))
                self.assertEqual(event.get("source_span"), locate(turns, reporter) if reporter else None)
                self.assertEqual([s["kind"] for s in support["sources"]], [kind] if kind else [])
                if kind:
                    self.assertEqual(event["factuality"], "not_asserted")
                    self.assertEqual(support["stance"], "attributed")
                    self.assertFalse(event["memory_eligible"])

    def test_nested_source_and_local_reset(self):
        turns = dialogue("🎈小辰说：“小陶说『我没买花瓶。』”我借了相机。")
        claim = frame(turns, "买")
        self.assertEqual([s["span"] for s in claim["support"]["sources"]],
                         [locate(turns, "小辰"), locate(turns, "小陶")])
        self.assertEqual(claim["source_span"], locate(turns, "小陶"))
        self.assertEqual(claim["support"]["subject"]["span"], locate(turns, "我"))
        self.assertEqual(claim["support"]["polarity"], "negative")
        own = frame(turns, "借")
        self.assertFalse(own["quoted"] or own["negated"])
        self.assertEqual(own["support"]["subject"]["relation"], "self")
        self.assertEqual(own["support"]["stance"], "affirmed")

    def test_mentions_are_bounded_by_the_reporting_clause(self):
        for text, owner in (("我没有去，但她说我买了花瓶。", "她"),
                            ("小辰说小陶说我买了花瓶。", "小陶"),
                            ("我说过了，后来又说我买了花瓶。", None),
                            ("她可能说过我买了花瓶。", None)):
            with self.subTest(text=text):
                turns = dialogue(text)
                event = frame(turns, "买")
                self.assertEqual(event.get("source_span"), locate(turns, owner) if owner else None)
                self.assertTrue(event["quoted"])
        self.assertEqual(event["support"]["stance"], "unknown")

    def test_matrix_negation_is_not_embedded_negation(self):
        for text, role, actor in (("小辰没说我买了花瓶。", "negative", "positive"),
                                  ("小辰说我没买花瓶。", "positive", "negative")):
            turns = dialogue(text)
            event = frame(turns, "买")
            source, = event["support"]["sources"]
            self.assertEqual(source["polarity"], role)
            self.assertEqual(event["support"]["polarity"], actor)
            self.assertIs(event["negated"], actor == "negative")
            self.assertEqual(source["negation"] + event["support"]["evidence"]["negated"],
                             [locate(turns, "没")])
            self.assertEqual(event.get("source_span"), locate(turns, "小辰") if role == "positive" else None)

    def test_polarity_and_realis_are_independent(self):
        for text, modality, negated, stance, status in (
            ("我买了花瓶。", "actual", False, "affirmed", "asserted"),
            ("我没买花瓶。", "actual", True, "denied", "not_asserted"),
            ("我不是没买花瓶。", "actual", False, "affirmed", "asserted"),
            ("我打算买花瓶。", "planned", False, "planned", "possible"),
            ("我打算不买花瓶。", "planned", True, "planned", "not_asserted"),
            ("我不打算买花瓶。", "planned", False, "unknown", "not_asserted"),
            ("如果我没买花瓶，就借相机。", "hypothetical", True, "hypothetical", "not_asserted"),
            ("我可能买了花瓶。", "unknown", False, "unknown", "possible"),
            ("我买了花瓶吗？", "unknown", False, "unknown", "unknown"),
        ):
            with self.subTest(text=text):
                turns = dialogue(text)
                event = frame(turns, "买")
                s = event["support"]
                self.assertEqual((s["modality"], event["negated"], s["stance"], event["status"]),
                                 (modality, negated, stance, status))
                self.assertEqual(event["status"], event["factuality"])
                self.assertEqual(event["hypothetical"], modality == "hypothetical")
                for group in s["evidence"].values():
                    for span in group:
                        validate_span(span, turns)
                if "不打算" in text:
                    self.assertEqual(s["evidence"]["operator_negation"], [locate(turns, "不")])

    def test_projection_preserves_backend_and_input(self):
        turns = dialogue("小岑说我买了花瓶，但我没有借相机。", "我打算买花瓶。")
        original = deepcopy(turns)
        baseline = decode_dialogue(turns, route="external_b")
        result = proposition.decode(turns)
        self.assertEqual(result, validate_result(result, turns))
        self.assertEqual(turns, original)
        self.assertEqual(result, proposition.decode(turns))
        self.assertEqual(result["provenance"]["mode"], "shadow")
        self.assertEqual(baseline["events"], decode_dialogue(turns)["events"])
        self.assertEqual(result["triples"], baseline["triples"])
        self.assertEqual(result["candidates"], baseline["candidates"])
        self.assertEqual(result["argument_candidates"], baseline["argument_candidates"])
        for e, b in zip(result["events"], baseline["events"], strict=True):
            self.assertEqual(e["predicate"], b["predicate"])
            self.assertEqual(e["confidence"], b["confidence"])
            self.assertEqual([(a["role"], a["span"]) for a in e["arguments"]],
                             [(a["role"], a["span"]) for a in b["arguments"]])
            self.assertTrue(all(a["status"] == e["status"] for a in e["arguments"]))
        denial = frame(turns, "借")
        self.assertEqual(denial["support"]["stance"], "denied")
        self.assertFalse(denial["quoted"])
        for invalid in ([], dialogue(""), dialogue("\ud800")):
            with self.assertRaises(ContractError):
                proposition.decode(invalid)


class CrossTurnEvidence(TestCase):
    def test_heading_credit_is_consumed_once(self):
        for heading in ("🧭小辰说：", "🧭小辰的留言："):
            with self.subTest(heading=heading):
                turns = dialogue(heading, "🌿我没买花瓶。", "我买了相机。")
                first = frame(turns, "买", 1)
                self.assertEqual(first.get("source_span"), locate(turns, "小辰"))
                self.assertTrue(first["negated"] and first["quoted"])
                self.assertEqual(first["support"]["subject"]["relation"], "other")
                link, = first["support"]["sources"]
                self.assertEqual(link["kind"], "pending_report")
                self.assertEqual(link["content"], [1, 0, utf16_length(turns[1]["text"])])
                self.assertEqual(frame(turns, "买", 2)["support"]["stance"], "affirmed")
                turns[1]["speaker"] = "B"
                self.assertFalse(frame(turns, "买", 1)["quoted"])

    def test_split_quote_ends_inside_delivery(self):
        for opening, reply in (("小辰说：“我买了花瓶。", "🌱我借了相机。”我寄了明信片。"),
                               ("小辰说：", "“🌱我借了相机。”我寄了明信片。")):
            with self.subTest(reply=reply):
                turns = dialogue(opening, reply)
                quoted = frame(turns, "借", 1)
                self.assertEqual(quoted.get("source_span"), locate(turns, "小辰"))
                self.assertEqual(quoted["support"]["subject"]["relation"], "other")
                self.assertEqual(len(quoted["support"]["sources"]), 1)
                live = frame(turns, "寄", 1)
                self.assertFalse(live["quoted"])
                self.assertEqual(live["support"]["subject"]["relation"], "self")

    def test_singular_caption_only_reaches_last_sentence(self):
        turns = dialogue("🎐我买了花瓶。我借了相机。", "刚才那句，是小岑说的。")
        self.assertFalse(frame(turns, "买")["quoted"])
        quoted = frame(turns, "借")
        self.assertEqual(quoted.get("source_span"), locate(turns, "小岑", 1))
        self.assertEqual(quoted["support"]["sources"][0]["content"], locate(turns, "我借了相机。"))
        turns[1]["speaker"] = "B"
        self.assertFalse(frame(turns, "借")["quoted"])

    def test_explicit_reference_links_predicate_role_time_and_owner(self):
        turns = dialogue("周二我借了相机。", "周四我借了相机。", "周二我买了相机。",
                         "周二我借了相机。", "周二借相机那句是小岑的原话。")
        turns[3]["speaker"] = "B"
        result = proposition.decode(turns)
        old = [e for e in result["events"] if e["predicate"][0] < 4]
        self.assertEqual(len(old), 4)
        self.assertEqual([e["predicate"] for e in old if e["quoted"]], [locate(turns, "借")])
        link, = old[0]["support"]["sources"]
        self.assertEqual(link["span"], locate(turns, "小岑", 4))
        self.assertEqual(link["target"], dict(original=locate(turns, "相机"), mention=locate(turns, "相机", 4)))
        self.assertEqual(link["kind"], "named_caption")
        for e in result["events"]:
            if e["predicate"][0] == 4:
                self.assertNotEqual(e["factuality"], "asserted")
        self.assertFalse(any(e["quoted"] for e in proposition.decode(turns, cross_turn=False)["events"]
                             if e["predicate"][0] < 4))

    def test_ambiguous_topic_does_not_choose_the_most_recent_event(self):
        turns = dialogue("我买了相机。", "我借了相机。", "相机那句是小陶的原话。")
        for word, turn in (("买", 0), ("借", 1)):
            event = frame(turns, word, turn)
            self.assertNotIn("source_span", event)
            self.assertFalse(event["quoted"])
            self.assertEqual(event["support"]["stance"], "unknown")
            self.assertEqual(event["support"]["alternatives"][0]["span"], locate(turns, "小陶", 2))

    def test_horizon_and_exact_mention(self):
        for gap in (49, 50):
            turns = dialogue("📷我买了相机。", *(["嗯。"] * (gap - 1)), "买相机那句是小陶的原话。")
            event = frame(turns, "买")
            self.assertIs(event["quoted"], gap == 49)
            if gap == 49:
                self.assertEqual(event["support"]["sources"][0]["target"]["original"], [0, 5, 7])
        for caption in ("买相机那句是小陶说的。", "借旧相机那句是小陶的原话。", "周五借相机那句是小陶说的。"):
            turns = dialogue("我借了相机。", caption)
            self.assertEqual(frame(turns, "借")["support"]["stance"], "affirmed")

    def test_no_forward_or_backward_credit_from_embedded_or_unlicensed_cues(self):
        for caption in ("上一句是小陶说的吗？", "上一句是小陶没说的。", "上一句是我自己说的。",
                        "她说：“刚才那句是小陶说的。”", "假如上一句是小陶说的。", "我撤回上一句。"):
            with self.subTest(caption=caption):
                self.assertFalse(frame(dialogue("我借了相机。", caption), "借")["quoted"])
        for opening in ("她没说：", "假如她说：", "她可能说：", "她说：“我买了花瓶。”", "我想说的是："):
            with self.subTest(opening=opening):
                self.assertFalse(frame(dialogue(opening, "我借了相机。"), "借", 1)["quoted"])

    def test_one_character_object_requires_action_and_local_argument(self):
        turns = dialogue("我买了茶。", "我喝了茶。", "买茶那句是小陶说的。")
        self.assertEqual(frame(turns, "买").get("source_span"), locate(turns, "小陶", 2))
        self.assertFalse(frame(turns, "喝", 1)["quoted"])
        self.assertFalse(frame(dialogue("我买了茶。", "茶那句是小陶说的。"), "买")["quoted"])

    def test_ambiguous_credits_cannot_grant_personal_identity(self):
        turns = dialogue("小辰说：", "我借了相机。", "上句是小苗说的。")
        event = frame(turns, "借", 1)
        self.assertTrue(event["quoted"])
        self.assertNotIn("source_span", event)
        self.assertEqual(event["support"]["subject"]["relation"], "unknown")
        self.assertEqual(len(event["support"]["alternatives"]), 2)
        turns = dialogue("小辰说：", "“我说『我买了花瓶。』”")
        claim = frame(turns, "买", 1)
        self.assertEqual(claim["support"]["subject"]["relation"], "other")
        self.assertEqual([s["relation"] for s in claim["support"]["sources"]], ["other", "other"])

    def test_local_credit_and_relay_do_not_assign_the_sender_as_author(self):
        turns = dialogue("我借了相机。", "我买了花瓶。上句是他讲的。")
        self.assertFalse(frame(turns, "借")["quoted"])
        self.assertEqual(frame(turns, "买", 1).get("source_span"), locate(turns, "他", 1))
        turns = dialogue("小岑转发给我：", "我借了相机。")
        quoted = frame(turns, "借", 1)
        self.assertTrue(quoted["quoted"])
        self.assertNotIn("source_span", quoted)
        self.assertEqual(quoted["support"]["subject"]["relation"], "unknown")
        self.assertFalse(frame(dialogue("小岑没转发给我：", "我借了相机。"), "借", 1)["quoted"])

    def test_disclaimed_source_differs_from_negation_of_the_action(self):
        turns = dialogue("我买了花瓶。", "刚才那句不是我说的。")
        claim = frame(turns, "买")
        self.assertEqual(claim["support"]["stance"], "unknown")
        self.assertEqual(claim["support"]["subject"]["relation"], "unknown")
        self.assertNotIn("source_span", claim)
        self.assertFalse(claim["negated"])
        self.assertEqual(claim["support"]["sources"][0]["kind"], "disclaimer")
