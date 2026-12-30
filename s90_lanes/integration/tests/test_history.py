"""End-to-end controls. Neither predicates nor arguments are supplied to the predictor."""
from copy import deepcopy
from unittest import TestCase

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import validate_result
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration.history import predict


def dialogue(*texts):
    return [dict(speaker="A", text=t) for t in texts]


def slots(result, turn):
    return {a["role"]: a["span"] for e in result["events"] if e["predicate"][0] == turn
            for a in e["arguments"]}


class RevisionTests(TestCase):
    def test_withdrawn_message_cannot_bind_again(self):
        turns = dialogue("我买了花瓶。", "我撤回上一句。", "我把它放在桌上。")
        before = deepcopy(turns)
        baseline = decode_dialogue(turns)
        self.assertEqual(slots(baseline, 2)["theme"], [0, 3, 5])
        result = predict(turns)
        self.assertEqual(slots(result, 2), {"actor": [2, 0, 1]})
        self.assertEqual(turns, before)
        self.assertEqual(decode_dialogue(turns), baseline)
        self.assertEqual([e["predicate"] for e in baseline["events"]],
                         [e["predicate"] for e in result["events"]])
        validate_result(result, turns)
        check_projection(project(result))
        self.assertEqual(result["diagnostics"]["history"][0]["reason"], "withdrawn")

    def test_control_itself_is_not_a_new_anchor(self):
        for cue in ("我取消了机票。", "取消。", "撤回订机票那句话。"):
            with self.subTest(cue=cue):
                turns = dialogue("我订了机票。", cue, "我把它退了。")
                self.assertIn("theme", slots(decode_dialogue(turns), 2))
                self.assertEqual(slots(predict(turns), 2), {"actor": [2, 0, 1]})

    def test_different_author_question_quote_and_conditional_do_not_retract(self):
        for cue, author in (("撤回上一条。", "B"), ("撤回上一条吗？", "A"),
                            ("他问：“撤回上一句？”", "A"), ("如果我撤回上一条呢？", "A")):
            turns = dialogue("我买了花瓶。", cue, "我把它放在桌上。")
            turns[1]["speaker"] = author
            self.assertEqual(slots(predict(turns), 2)["theme"], [0, 3, 5], cue)

    def test_corrected_value_is_a_real_utf16_candidate(self):
        turns = dialogue("我买了花瓶。", "说错了，是🍵壶。", "我把它放在桌上。")
        result = predict(turns)
        self.assertEqual(slots(result, 2)["theme"], [1, 5, 8])
        arg, = [a for a in result["events"][-1]["arguments"] if a["role"] == "theme"]
        self.assertEqual(arg["provenance"]["route"], result["diagnostics"]["route"])
        self.assertTrue(any(a["predicate"] == [2, 3, 5] and a["role"] == "theme"
                            and a["span"] == arg["span"] for a in result["argument_candidates"]))
        check_projection(project(result))

    def test_named_slot_edit_preserves_sibling_and_ignores_unmatched_name(self):
        for old, expected in (("小李", [1, 6, 8]), ("小周", [0, 0, 2])):
            turns = dialogue("小李买了书。", f"不是{old}，是小张。", "他把它放在桌上。")
            self.assertEqual(slots(predict(turns), 2), {"actor": expected, "theme": [0, 4, 5]})

    def test_independent_remention_does_not_revive_the_withdrawn_span(self):
        turns = dialogue("我买了花瓶。", "撤回上一条。", "我又买了花瓶。", "我把它放在桌上。")
        self.assertEqual(slots(predict(turns), 3)["theme"], [2, 4, 6])


class TopicTests(TestCase):
    def test_non_lifo_return_restores_both_roles_and_survives_followup(self):
        turns = dialogue("小李买了花瓶。", "另外，小陈买了茶壶。", "对了，小唐买了水杯。",
                         "说回小李。", "她把它放在桌上。", "她又找到了它。")
        result = predict(turns)
        expected = {"actor": [0, 0, 2], "theme": [0, 4, 6]}
        for t in (4, 5):
            self.assertEqual(slots(result, t), expected)
        check_projection(project(result))

    def test_topic_from_object_in_same_turn_and_local_subject_priority(self):
        turns = dialogue("小李买了花瓶。", "小陈买了茶壶。", "说回花瓶，我把它放在桌上。")
        self.assertEqual(slots(predict(turns), 2), {"actor": [2, 5, 6], "theme": [0, 4, 6]})
        turns[2]["text"] = "小李把它放在桌上。"
        self.assertEqual(slots(predict(turns), 2), {"actor": [2, 0, 2], "theme": [0, 4, 6]})

    def test_explicit_return_reaches_beyond_b_pool_but_expires(self):
        for distance in (23, 49, 50):
            turns = dialogue("我买了🍵壶。", *(["嗯。"] * (distance - 2)),
                             "说回🍵壶。", "我把它放在桌上。")
            result = predict(turns)
            self.assertEqual(slots(result, distance).get("theme"),
                             [0, 3, 6] if distance < 50 else None)
            check_projection(project(result))

    def test_unresolved_or_retracted_topic_cannot_inherit_nearest_neighbor(self):
        for cue in ("说回玻璃花瓶。", "说回花瓶。", "换个话题。"):
            turns = dialogue("我买了花瓶。", "我撤回上一条。", "我买了茶壶。",
                             cue, "我把它放在桌上。")
            self.assertEqual(slots(predict(turns), 4), {"actor": [4, 0, 1]}, cue)

    def test_cancelled_order_cannot_hide_another_named_order(self):
        turns = dialogue("我订了船票。", "我订了机票。", "我取消了船票。",
                         "说回机票。", "我把它退了。")
        self.assertEqual(slots(predict(turns), 4)["theme"], [1, 3, 5])

    def test_ambiguous_return_keeps_local_roles_until_disambiguated(self):
        turns = dialogue("小李买了花瓶。", "小李买了茶壶。", "回到小李。", "我把它放在桌上。",
                         "说回花瓶。", "我又找到了它。")
        result = predict(turns)
        self.assertEqual(slots(result, 3), {"actor": [3, 0, 1]})
        self.assertEqual(slots(result, 5)["theme"], [0, 4, 6])


class AliasTests(TestCase):
    def test_exact_alias_uses_primary_mention_and_does_not_rewrite_local_actor(self):
        turns = dialogue("小李也叫阿月。", "她买了花瓶。")
        self.assertEqual(slots(predict(turns), 1)["actor"], [0, 0, 2])
        turns = dialogue("小李也叫阿月。", "小李买了花瓶。", "小陈买了茶壶。", "阿月把它放在桌上。")
        self.assertEqual(slots(predict(turns), 3), {"actor": [3, 0, 2], "theme": [1, 4, 6]})
        turns[3:] = dialogue("说回阿月。", "她把它放在桌上。")
        self.assertEqual(slots(predict(turns), 4), {"actor": [1, 0, 2], "theme": [1, 4, 6]})

    def test_competing_aliases_and_other_authors_are_not_last_writer_wins(self):
        turns = dialogue("小李也叫阿月。", "小江也叫阿月。", "她买了花瓶。")
        self.assertEqual(slots(predict(turns), 2), {"theme": [2, 3, 5]})
        turns[1]["speaker"] = "B"
        self.assertEqual(slots(predict(turns), 2), {"theme": [2, 3, 5]})
        turns[2]["speaker"] = "B"
        self.assertEqual(slots(predict(turns), 2)["actor"], [1, 0, 2])

    def test_alias_scope_is_per_author_for_named_topic_returns(self):
        turns = dialogue("小李也叫阿月。", "小李买了花瓶。", "小江也叫阿月。", "小江买了茶壶。",
                         "说回阿月。", "她把它放在桌上。")
        self.assertFalse(slots(predict(turns), 5))
        for t in (2, 3):
            turns[t]["speaker"] = "B"
        self.assertEqual(slots(predict(turns), 5), {"actor": [1, 0, 2], "theme": [1, 4, 6]})

    def test_quoted_or_withdrawn_aliases_cannot_establish_owner(self):
        for introduction in ("听说小李也叫阿月。", "他说：“小李也叫阿月。”", "如果小李也叫阿月。"):
            turns = dialogue(introduction, "小李买了花瓶。", "说回阿月。", "她把它放在桌上。")
            self.assertFalse(slots(predict(turns), 3))
        turns = dialogue("小李也叫阿月。", "我撤回上一句。", "她买了花瓶。")
        self.assertEqual(slots(predict(turns), 2), {"theme": [2, 3, 5]})


class ParticipantTests(TestCase):
    def test_giver_not_first_person_recipient_is_available_to_a_later_pronoun(self):
        for verb in ("给我发了文件", "帮我搬家"):
            turns = dialogue(f"小陈{verb}。", "他问了时间。")
            self.assertEqual(slots(predict(turns), 1), {"actor": [0, 0, 2], "theme": [1, 3, 5]})
        turns = dialogue("我见过小陈。", "对方记得我。")
        self.assertEqual(slots(predict(turns), 1)["experiencer"], [0, 3, 5])

    def test_interference_without_another_subject_can_be_skipped(self):
        turns = dialogue("🌿小陈给我发了文件。", "今天热吗？", "他改了标题。")
        self.assertEqual(slots(predict(turns), 2)["actor"], [0, 2, 4])
        turns[1]["text"] = "小吴来了。"
        self.assertEqual(slots(predict(turns), 2)["actor"], [1, 0, 2])

    def test_withdrawn_ambiguous_and_indirect_heads_are_ineligible(self):
        for turns in (dialogue("小陈给我发了消息。", "我撤回上一句。", "他问了时间。"),
                      dialogue("阿明跟小林给我寄了文件。", "他问了时间。"),
                      dialogue("小陈给我发了消息。", "小赵给我发了照片。", "他问了时间。"),
                      dialogue("小陈给我发了消息。", "换个话题。", "他问了时间。")):
            self.assertNotIn("actor", slots(predict(turns), len(turns) - 1))

    def test_recipient_does_not_displace_local_actor(self):
        turns = dialogue("小蓝昨晚发烧了。", "我给她买了药。")
        result = predict(turns)
        self.assertEqual(slots(result, 1), {"actor": [1, 0, 1], "recipient": [0, 0, 2], "theme": [1, 5, 6]})
        check_projection(project(result))
        turns = dialogue("阿黄饿了。", "我给它买了狗粮。")
        self.assertEqual(slots(predict(turns), 1)["recipient"], [0, 0, 2])
        turns = dialogue("外婆感冒了。", "我去商场给她买了衣服。")
        self.assertEqual(slots(predict(turns), 1)["recipient"], [0, 0, 2])

    def test_condition_question_exposes_a_topic_without_asserting_the_state(self):
        for question in ("🍀可乐怎么湿了？", "🍀电扇为什么坏了？"):
            turns = dialogue(question, "我给它换了电池。")
            result = predict(turns)
            self.assertEqual(slots(result, 1)["recipient"], [0, 2, 4])
            self.assertEqual(result["events"][0]["status"], "unknown")

    def test_object_topic_does_not_inherit_the_previous_human_actor(self):
        turns = dialogue("我买了茶壶。", "那件东西已经拆开了。")
        self.assertEqual(slots(predict(turns), 1), {"theme": [0, 3, 5]})
        turns[1]["text"] = "它后来丢了。"
        self.assertEqual(slots(predict(turns), 1), {"theme": [0, 3, 5]})
        turns[1]["text"] = "我把它放在桌上。"
        self.assertEqual(slots(predict(turns), 1), {"actor": [1, 0, 1], "theme": [0, 3, 5]})


class ThemeEvidenceTests(TestCase):
    def test_question_particle_is_outside_the_historical_object(self):
        turns = dialogue("小周买了台灯吗？", "买了。")
        out = predict(turns)
        self.assertEqual(slots(out, 0), slots(decode_dialogue(turns), 0))
        self.assertEqual(slots(out, 1)["theme"], [0, 4, 6])

    def test_embedded_action_and_transfer_recipient_are_not_part_of_theme(self):
        for texts, expected in ((("我寄给小张两盒茶。", "你收到了吗？"), [0, 5, 8]),
                                (("你记得带钥匙。", "带了。"), [0, 4, 6])):
            turns = dialogue(*texts)
            self.assertEqual(slots(predict(turns), 1)["theme"], expected)

    def test_temporal_prompt_does_not_become_an_object(self):
        turns = dialogue("我买了蛋糕。", "现在呢？", "我把它放在桌上。")
        self.assertEqual(slots(predict(turns), 2)["theme"], [0, 3, 5])
        turns = dialogue("我买了蛋糕。", "我撤回上一句。", "现在呢？", "我把它放在桌上。")
        self.assertNotIn("theme", slots(predict(turns), 3))

    def test_possessive_question_supplies_an_elliptical_answer_not_an_overt_one(self):
        for answer, expected in (("我洗了。", [1, 3, 5]), ("我洗了衣服。", [2, 3, 5])):
            turns = dialogue("我买了花瓶。", "小赵的杯子呢？", answer)
            self.assertEqual(slots(predict(turns), 2)["theme"], expected)
        turns = dialogue("哥哥的钢笔呢？", "我找到了。")
        self.assertEqual(slots(predict(turns), 1)["theme"], [0, 3, 5])

    def test_new_postverbal_object_beats_previous_topic(self):
        turns = dialogue("小王订了票。", "小陈发来了确认邮件。")
        result = predict(turns)
        sent = next(e for e in result["events"] if e["predicate"] == [1, 2, 4])
        self.assertEqual([a["span"] for a in sent["arguments"] if a["role"] == "theme"], [[1, 5, 9]])
        check_projection(project(result))


class AnswerTests(TestCase):
    def test_action_count_leaves_fronted_object_and_addressee_implicit(self):
        for subject in ("", "我"):
            turns = dialogue("那份文件你看过吗？", f"{subject}读了两遍。")
            turns[1]["speaker"] = "B"
            result = predict(turns)
            self.assertEqual(slots(result, 1), {"theme": [0, 0, 4],
                                                "actor": [1, 0, 1] if subject else [0, 4, 5]})
            check_projection(project(result))

    def test_no_implicit_answer_for_self_reply_non_count_or_new_clause(self):
        for answer, speaker in (("读了两遍。", "A"), ("我读了小说。", "B"), ("换个话题，读了两遍。", "B")):
            turns = dialogue("那份文件你看过吗？", answer)
            turns[1]["speaker"] = speaker
            self.assertEqual(slots(predict(turns), 1), slots(decode_dialogue(turns), 1))

    def test_possessive_question_applies_to_first_answer_clause_only(self):
        turns = dialogue("哥哥的钢笔呢？", "我找到了，放在桌上了。")
        result = predict(turns)
        first, second = result["events"]
        self.assertIn([0, 3, 5], [a["span"] for a in first["arguments"]])
        self.assertNotIn([0, 3, 5], [a["span"] for a in second["arguments"]])


class RevisionChainTests(TestCase):
    def test_correction_of_correction_and_its_withdrawal(self):
        turns = dialogue("我买了花瓶。", "说错了，是茶壶。", "不是茶壶，是水杯。", "我把它放在桌上。")
        self.assertEqual(slots(predict(turns), 3)["theme"], [2, 6, 8])
        turns[2]["text"] = "我撤回上一句。"
        self.assertNotIn("theme", slots(predict(turns), 3))
        turns[2]["speaker"] = "B"
        self.assertEqual(slots(predict(turns), 3)["theme"], [1, 5, 7])

    def test_named_value_edit_does_not_consume_the_more_recent_topic(self):
        turns = dialogue("我买了花瓶。", "我买了茶壶。", "不是花瓶，是水杯。",
                         "说回水杯。", "我把它放在桌上。")
        self.assertEqual(slots(predict(turns), 4)["theme"], [2, 6, 8])
        turns[3]["text"] = "说回茶壶。"
        self.assertEqual(slots(predict(turns), 4)["theme"], [1, 3, 5])

    def test_time_and_person_corrections_do_not_become_the_object(self):
        for cue in ("说错了，是小陈。", "说错了，是昨天。"):
            turns = dialogue("我买了花瓶。", cue, "我把它放在桌上。")
            self.assertNotEqual(slots(predict(turns), 2).get("theme", [-1])[0], 1)

    def test_only_the_control_clause_is_blocked_and_duplicates_are_idempotent(self):
        turns = dialogue("我订了船票。", "我取消船票，又订了机票。", "我把它退了。")
        self.assertEqual(slots(predict(turns), 2)["theme"], [1, 9, 11])
        turns = dialogue("我订了船票。", "我取消了船票。", "我取消了船票。", "我把它退了。")
        self.assertNotIn("theme", slots(predict(turns), 3))

    def test_negated_or_interrogative_cancellation_leaves_positive_evidence(self):
        for cue in ("他没有取消船票。", "我取消船票了吗？"):
            turns = dialogue("我订了船票。", cue, "我把它退了。")
            self.assertEqual(slots(predict(turns), 2)["theme"], [0, 3, 5])

    def test_cancel_the_latest_value_even_after_speaker_repairs(self):
        turns = dialogue("我订了船票。", "说错了，是机票。", "我取消了机票。",
                         "说回机票。", "我把它退了。")
        self.assertNotIn("theme", slots(predict(turns), 4))
        turns[2]["speaker"] = "B"
        self.assertEqual(slots(predict(turns), 4)["theme"], [1, 5, 7])
        turns = dialogue("我买了茶壶。", "我买了花瓶。", "不是茶壶，是水杯。",
                         "我取消了花瓶。", "说回花瓶。", "我把它放在桌上。")
        self.assertNotIn("theme", slots(predict(turns), 5))

    def test_question_link_tracks_later_revision_instead_of_copying_answer(self):
        turns = dialogue("我订了船票。", "我取消船票了吗？", "不是船票，是机票。", "我把它退了。")
        self.assertEqual(slots(predict(turns), 3)["theme"], [2, 6, 8])

    def test_inline_restart_retires_only_the_first_object(self):
        turns = dialogue("我买了茶壶，不对，我买了水杯。", "说回茶壶。", "我把它放在桌上。")
        self.assertNotIn("theme", slots(predict(turns), 2))
        turns[1]["text"] = "说回水杯。"
        self.assertEqual(slots(predict(turns), 2)["theme"], [0, 12, 14])


class IntroductionTests(TestCase):
    def test_clipped_actor_keeps_full_local_alias_for_later_references(self):
        turns = dialogue("我叫阿杰。", "叫我杰哥也行。", "🌱杰哥买了花瓶。", "他要出门。",
                         "说回杰哥。", "他把它放在桌上。")
        result = predict(turns)
        actor, = [a for e in result["events"] if e["predicate"][0] == 2
                  for a in e["arguments"] if a["role"] == "actor"]
        self.assertEqual(actor["span"], [0, 2, 4])
        self.assertEqual(actor["mention_span"], [2, 2, 4])
        self.assertEqual(slots(result, 3)["actor"], [2, 2, 4])
        self.assertEqual(slots(result, 5), {"actor": [2, 2, 4], "theme": [2, 6, 8]})
        check_projection(project(result))

    def test_alias_must_end_at_the_actor_boundary_and_be_the_subject(self):
        for clause in ("杰哥要出门。", "杰哥今天出门。"):
            turns = dialogue("我叫阿杰。", "叫我杰哥也行。", clause)
            self.assertEqual(slots(predict(turns), 2)["actor"], [0, 2, 4])
        for clause in ("杰哥哥要出门。", "杰哥家买了花。", "杰哥让小李买了茶。", "杰哥的哥哥买了茶。"):
            turns = dialogue("我叫阿杰。", "叫我杰哥也行。", clause)
            self.assertEqual(slots(predict(turns), 2), slots(decode_dialogue(turns), 2))

    def test_immediate_alias_cites_both_definition_and_current_mention(self):
        for intro, expected in ((("小李又叫阿月。",), [0, 0, 2]),
                                (("我叫小李，大家也叫我阿月。",), [0, 2, 4]),
                                (("我叫小李。", "叫我阿月也行。"), [0, 2, 4])):
            turns = dialogue(*intro, "阿月买了花瓶。")
            result = predict(turns)
            actor, = [a for a in result["events"][-1]["arguments"] if a["role"] == "actor"]
            self.assertEqual(actor["span"], expected)
            self.assertEqual(actor["mention_span"], [len(intro), 0, 2])
            check_projection(project(result))

    def test_other_speaker_conflict_and_report_keep_explicit_mention_local(self):
        turns = dialogue("小李又叫阿月。", "阿月买了花瓶。")
        turns[1]["speaker"] = "B"
        self.assertEqual(slots(predict(turns), 1)["actor"], [1, 0, 2])
        turns = dialogue("小李又叫阿月。", "小江也叫阿月。", "阿月买了花瓶。")
        self.assertEqual(slots(predict(turns), 2)["actor"], [2, 0, 2])
        turns = dialogue("小李又叫阿月。", "他问：“阿月买了花瓶吗？”")
        self.assertEqual(slots(predict(turns), 1)["actor"], [1, 4, 6])

    def test_untrusted_alias_mention_cannot_leak_from_b_into_next_pronoun(self):
        for cue in ("如果小李也叫阿月。", "他说小李也叫阿月。", "他说：“小李也叫阿月。”"):
            turns = dialogue(cue, "她买了书。")
            self.assertNotIn("actor", slots(predict(turns), 1))
