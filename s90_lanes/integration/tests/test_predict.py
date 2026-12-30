"""Public one-pass inference over the unchanged external B predicates."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import RouteUnavailable, decode_dialogue
from s90_integrated.schema import ContractError, validate_result
from s90_lanes.eval.worker import check_projection, project, resolve
from s90_lanes.integration import analyze_dialogue, history, project_decoded, proposition
from .test_history import dialogue, slots


class PublicPrediction(TestCase):
    def setUp(self):
        self.predict = resolve("s90_lanes.integration:predict", None)

    def test_invalid_speaker_is_rejected_before_either_projection(self):
        turns = dialogue("我买了花瓶。")
        raw = decode_dialogue(turns, route="external_b")
        turns[0]["speaker"] = "\ud800"
        with patch.object(proposition, "decode_dialogue", wraps=decode_dialogue) as backend:
            with self.assertRaises(ContractError):
                self.predict(turns)
            backend.assert_not_called()
        with self.assertRaises(ContractError):
            project_decoded(turns, raw)
        self.assertEqual(analyze_dialogue(turns)["diagnostics"]["errors"], {"input": "invalid_turns"})

    def test_unavailable_explicit_predictor_is_never_retried_or_scored_as_empty(self):
        turns = dialogue("小陈说：", "我买了花瓶。")
        for error in (RouteUnavailable("private details"), OSError("private details"), SystemExit(2)):
            with self.subTest(failure=type(error).__name__), \
                    patch.object(proposition, "decode_dialogue", side_effect=error) as backend, \
                    patch.object(history, "decode_dialogue") as second_pass:
                with self.assertRaises(RouteUnavailable) as caught:
                    self.predict(turns)
                self.assertNotIn("private details", str(caught.exception))
                backend.assert_called_once_with(turns, route="external_b")
                second_pass.assert_not_called()

    def test_invalid_backend_output_cannot_enter_source_projection(self):
        turns = dialogue("小陈说：", "我买了花瓶。")
        original = deepcopy(turns)
        for fault in ("mutation", "route", "triples", "argument", "incomplete"):
            def broken(rows, *, route):
                raw = decode_dialogue(rows, route=route)
                if fault == "mutation":
                    rows[0]["speaker"] = "B"
                elif fault == "route":
                    raw["diagnostics"]["route"] = "other"
                elif fault == "triples":
                    raw["triples"].pop()
                elif fault == "argument":
                    raw["events"][-1]["arguments"][0].pop("provenance")
                else:
                    raw.pop("candidates")
                return raw

            with self.subTest(fault=fault), patch.object(proposition, "decode_dialogue", side_effect=broken), \
                    patch.object(proposition, "_project", wraps=proposition._project) as projection:
                with self.assertRaises(ContractError):
                    self.predict(turns)
                self.assertEqual(projection.call_count, 0)
                self.assertEqual(turns, original)

    def test_direct_and_predecoded_paths_agree_on_sources_edits_and_role_traces(self):
        for lines, speakers in (
                (("🌿小陈买了花瓶。", "也买了茶吗？", "他说自己没买。"), "ABA"),
                (("我买了花瓶。", "小陈说：", "不是花瓶，是相机。", "我把它放在桌上。"), "AAAA"),
                (("我买了花瓶。", "说错了，是🍵杯。", "我把它放在桌上。"), "AAA"),
                (("🌱我借了相机。", "上一句是小陈说的。", "我又买了茶。"), "AAA"),
                (("🌱我借了相机。", "上一句是小陈说的。", "我又买了茶。"), "ABA")):
            turns = [dict(speaker=s, text=line) for s, line in zip(speakers, lines, strict=True)]
            with self.subTest(lines=lines, speakers=speakers):
                raw = analyze_dialogue(turns)
                self.assertFalse(raw["diagnostics"]["errors"])
                direct = self.predict(turns)
                with patch.object(proposition, "decode_dialogue") as backend, \
                        patch.object(history, "decode_dialogue") as second_pass:
                    supplied = project_decoded(turns, raw)
                    backend.assert_not_called()
                    second_pass.assert_not_called()
                self.assertEqual(project(direct), project(supplied))
                self.assertEqual(direct["diagnostics"]["history"], supplied["diagnostics"]["history"])
                self.assertTrue(direct["events"])
                for left, right in zip(direct["events"], supplied["events"], strict=True):
                    self.assertEqual(left["support"], right["support"])
                    self.assertFalse(left["memory_eligible"] or right["memory_eligible"])
                check_projection(project(direct))

    def test_one_decode_carries_both_layers_and_preserves_default(self):
        turns = dialogue("我买了茶壶。", "说错了，是🍵杯。", "我把它放在桌上。", "小陈说：“我没买花。”")
        original = deepcopy(turns)
        baseline = decode_dialogue(turns)
        with patch.object(proposition, "decode_dialogue", wraps=decode_dialogue) as backend, \
             patch.object(history, "decode_dialogue", side_effect=AssertionError("second pass")):
            result = self.predict(turns)
            backend.assert_called_once_with(turns, route="external_b")
        self.assertEqual(turns, original)
        self.assertEqual(decode_dialogue(turns), baseline)
        self.assertEqual(self.predict(turns), result)
        self.assertEqual(result["candidates"], baseline["candidates"])
        self.assertEqual([e["predicate"] for e in result["events"]], [e["predicate"] for e in baseline["events"]])
        self.assertEqual(result["diagnostics"]["route"], result["provenance"]["route"])
        self.assertEqual(result["diagnostics"]["extra_generative_calls"], 0)
        self.assertEqual(result["provenance"]["mode"], "candidate")
        self.assertEqual(slots(result, 2)["theme"], [1, 5, 8])
        self.assertEqual(result["events"][-1]["source_span"], [3, 0, 2])
        self.assertTrue(result["events"][-1]["negated"])
        for event in result["events"]:
            self.assertFalse(event["memory_eligible"])
            self.assertEqual(event["support"]["target"], event["predicate"])
            self.assertTrue(all(a["status"] == event["status"] for a in event["arguments"]))
        validate_result(result, turns)
        check_projection(project(result))
        with self.assertRaises(ContractError):
            self.predict(dialogue(""))

    def test_quoted_repairs_without_selected_predicates_cannot_change_live_objects(self):
        for fragment in (("小陈说：", "不是花瓶，是相机。"),
                         ("小陈的短信：", "不是花瓶，是相机。"),
                         ("不是花瓶，是相机。", "上一句是小陈说的。")):
            turns = dialogue("我买了花瓶。", *fragment, "我把它放在桌上。")
            self.assertEqual(slots(self.predict(turns), 3)["theme"], [0, 3, 5])
        for heading in ("小陈没说：", "我想说的是："):
            turns = dialogue("我买了花瓶。", heading, "不是花瓶，是相机。", "我把它放在桌上。")
            self.assertEqual(slots(self.predict(turns), 3)["theme"], [2, 6, 8])

    def test_reported_alias_and_question_are_not_personal_declarations(self):
        for declaration in (("小陈说：", "小李也叫阿月。"), ("小陈说：", "我叫小李。", "叫我阿月也行。")):
            turns = dialogue(*declaration, "阿月买了花瓶。")
            t = len(declaration)
            self.assertEqual(slots(self.predict(turns), t)["actor"], [t, 0, 2])
        turns = dialogue("小陈说：", "哥哥的钢笔呢？", "我找到了。")
        self.assertNotIn("theme", slots(self.predict(turns), 2))
        turns[0]["speaker"] = "B"
        self.assertEqual(slots(self.predict(turns), 2)["theme"], [1, 3, 5])

    def test_quoted_control_does_not_mutate_or_mask_the_original_order(self):
        for cancellation in ("取消。", "我取消了船票。"):
            turns = dialogue("我订了船票。", "小陈说：", cancellation, "我把它退了。")
            self.assertEqual(slots(self.predict(turns), 3)["theme"], [0, 3, 5])
            turns[3:] = dialogue("说回船票。", "我把它退了。")
            self.assertEqual(slots(self.predict(turns), 4)["theme"], [0, 3, 5])
        turns = dialogue("我订了船票。", "小陈说：", "取消。", "我取消了船票。", "我把它退了。")
        self.assertNotIn("theme", slots(self.predict(turns), 4))

    def test_quote_changes_first_person_reference_but_preserves_mentioned_objects(self):
        turns = dialogue("小陈说：", "我买了花瓶。", "又买了相机。")
        self.assertNotIn("actor", slots(self.predict(turns), 2))
        turns = dialogue("小周说“我喜欢这本书”。", "但她没有借走它。")
        self.assertEqual(slots(self.predict(turns), 1), {"actor": [0, 0, 2], "theme": [0, 7, 10]})

    def test_reporter_pronoun_links_a_named_participant_even_when_the_action_was_denied(self):
        for previous, report, role in (("🌿小吴没有参加聚餐。", "🍀他说自己感冒了。", "experiencer"),
                                       ("🌿小李喜欢这本书。", "🍀她说自己没买票。", "actor")):
            turns = dialogue(previous, report)
            turns[1]["speaker"] = "B"
            before = proposition.decode(turns)
            result = self.predict(turns)
            target = result["events"][-1]
            self.assertEqual(before["events"][-1]["source_span"], [1, 2, 3])
            self.assertEqual(target["source_span"], [0, 2, 4])
            self.assertEqual(target["support"]["sources"][0]["span"], [1, 2, 3])
            self.assertEqual(target["support"]["sources"][0]["antecedent"], [0, 2, 4])
            self.assertEqual(target["support"]["subject"]["span"], [1, 4, 6])
            self.assertEqual(target["support"]["subject"]["relation"], "other")
            self.assertEqual(target["support"]["subject"]["antecedent"], [0, 2, 4])
            self.assertEqual(slots(result, 1)[role], [0, 2, 4])
            arg, = [a for a in target["arguments"] if a["role"] == role]
            self.assertEqual(arg["mention_span"], [1, 4, 6])
            self.assertEqual(arg["status"], "not_asserted")
            self.assertEqual(result["events"][0], before["events"][0])
            for key in ("negated", "quoted", "source", "status", "factuality", "memory_eligible"):
                self.assertEqual(target[key], before["events"][-1][key])
            check_projection(project(result))

    def test_indirect_reporter_does_not_take_over_a_distinct_embedded_subject(self):
        for report, actor in (("她说我买了车票。", [1, 2, 3]), ("她说小陈买了车票。", [1, 2, 4])):
            turns = dialogue("小李买了花瓶。", report)
            out = self.predict(turns)
            event = out["events"][-1]
            self.assertEqual(event["source_span"], [0, 0, 2])
            self.assertEqual(slots(out, 1)["actor"], actor)
            self.assertNotIn("antecedent", event["support"]["subject"])

    def test_reported_plan_uses_its_reporter_only_for_an_omitted_subject(self):
        for line, owner, day in (("他说今晚要照顾孩子。", [0, 0, 2], [1, 2, 4]),
                                 ("她说明天要买花。", [0, 0, 2], [1, 2, 4]),
                                 ("她说打算买花。", [0, 0, 2], None),
                                 ("🌻小胡说明早要买花。", [1, 2, 4], [1, 5, 7])):
            with self.subTest(line=line):
                turns = dialogue("小梁拒绝了加班请求。", line)
                turns[1]["speaker"] = "B"
                out = self.predict(turns)
                target = out["events"][-1]
                self.assertEqual(slots(out, 1).get("actor"), owner)
                self.assertEqual(slots(out, 1).get("time"), day)
                self.assertEqual(target["source_span"], owner)
                self.assertEqual(target["support"]["modality"], "planned")
                self.assertEqual(target["support"]["subject"],
                                 dict(antecedent=owner, span=None, relation="other", basis="reporter"))
                self.assertEqual((target["source"], target["status"]), ("reported", "not_asserted"))
                self.assertFalse(target["memory_eligible"])
                check_projection(project(out))

    def test_no_inferred_reporter_as_actor_across_independent_subject_or_uncertainty(self):
        for line in ("他说我今晚要买花。", "她说今晚要我买花。", "她说小谢今晚要买花。",
                     "她说今晚要下雨。", "她没说今晚要买花。", "她说今晚要买花吗？",
                     "她说如果今晚要买花。", "她说明天可能买花。", "她说已经买了花。"):
            turns = dialogue("小李买了书。", line)
            out = self.predict(turns)
            self.assertEqual(slots(out, 1), slots(proposition.decode(turns), 1), line)
            self.assertNotEqual(out["events"][-1]["support"]["subject"]["basis"], "reporter")

    def test_reference_to_the_reflexive_follows_the_original_person_and_later_correction(self):
        for cue, expected in (("嗯。", [0, 0, 2]), ("不是小李，是小胡。", [2, 6, 8])):
            turns = dialogue("小李买了花瓶。", "他说自己买了茶。", cue, "他把它放在桌上。")
            turns[1]["speaker"] = turns[3]["speaker"] = "B"
            out = self.predict(turns)
            self.assertEqual(slots(out, 1)["actor"], [0, 0, 2])
            self.assertEqual(slots(out, 3), {"actor": expected, "theme": [1, 6, 7]})
            check_projection(project(out))

    def test_reported_answer_can_cross_one_aligned_subjectless_question(self):
        turns = dialogue("🌿小陈买了花瓶。", "也买了茶吗？", "他说自己没买。")
        turns[1]["speaker"] = "B"
        out = self.predict(turns)
        answer = out["events"][-1]
        self.assertEqual(answer["source_span"], [0, 2, 4])
        self.assertEqual(answer["support"]["sources"][0]["question"], [1, 1, 2])
        self.assertEqual(slots(out, 2), {"actor": [0, 2, 4], "theme": [1, 3, 4]})
        self.assertEqual(answer["support"]["polarity"], "negative")
        self.assertEqual(out["events"][1]["status"], "unknown")
        check_projection(project(out))

    def test_unaligned_questions_and_competing_names_do_not_bridge_a_report(self):
        for question, speakers in (("小吴感冒了吗？", "ABA"), ("也买了茶吗？", "ABA"),
                                   ("感冒了吗？", "ABC"), ("感冒了吗？", "AAA"),
                                   ("如果感冒了呢？", "ABA"), ("换个话题，感冒了吗？", "ABA")):
            turns = dialogue("小李没来。", question, "他说自己感冒了。")
            for turn, speaker in zip(turns, speakers):
                turn["speaker"] = speaker
            target = self.predict(turns)["events"][-1]
            self.assertEqual(target["source_span"], [2, 0, 1], (question, speakers))
            self.assertNotIn("question", target["support"]["sources"][0])

    def test_reporter_requires_an_uncontested_live_name_and_a_licensed_source(self):
        for previous in ("小陈给小李寄了快递。", "小陈和小李买了书。", "小陈买了茶，小李买了书。",
                         "如果小陈没来，我就取消。", "小陈来了吗？", "小李说买了茶。", "小陈说：“我买了花。”"):
            turns = dialogue(previous, "他说自己感冒了。")
            target = self.predict(turns)["events"][-1]
            self.assertEqual(target["source_span"], [1, 0, 1], previous)
            self.assertNotIn("antecedent", target["support"]["sources"][0])
            self.assertEqual(target["arguments"][0]["span"], [1, 2, 4])
        for report in ("他没说自己感冒了。", "他说：“小吴说自己感冒了。”"):
            turns = dialogue("小李买了书。", report)
            out = self.predict(turns)
            self.assertEqual(out["events"][-1], proposition.decode(turns)["events"][-1])

    def test_beneficiary_cannot_replace_the_agent_of_a_completed_action(self):
        turns = dialogue("我在公园丢过钱包。", "后来呢？", "🍀体育老师帮我找到了。")
        turns[1]["speaker"] = "B"
        out = self.predict(turns)
        self.assertEqual(slots(out, 2), {"actor": [2, 2, 6], "recipient": [2, 7, 8], "theme": [0, 6, 8]})
        self.assertEqual(out["events"][-1]["support"]["subject"]["span"], slots(out, 2)["actor"])
        self.assertEqual(out["events"][-1]["status"], "asserted")
        check_projection(project(out))

    def test_retraction_changes_the_claim_without_denial_or_loss_of_evidence(self):
        for cue in ("我撤回上一句。", "撤回买花瓶那句话。", "说错了，是水杯。"):
            turns = dialogue("我买了花瓶。", cue)
            out = self.predict(turns)
            old = out["events"][0]
            self.assertEqual((old["status"], old["factuality"]), ("not_asserted", "not_asserted"))
            self.assertTrue(all(a["status"] == old["status"] for a in old["arguments"]))
            self.assertEqual(slots(out, 0)["theme"], [0, 3, 5])
            self.assertEqual(old["support"]["stance"], "withdrawn")
            self.assertEqual(old["support"]["polarity"], "positive")
            self.assertFalse(old["negated"])
            self.assertEqual(old["support"]["evidence"]["revision"], [[1, 0, len(cue)]])
            self.assertFalse(any(e["status"] == "asserted" and e["lemma"] == "买" for e in out["events"]))
            check_projection(project(out))

    def test_correction_across_a_question_preserves_other_slots_for_topic_return(self):
        turns = dialogue("小吴买了花瓶。", "谁？", "口误，是小胡。", "说回小胡。", "他把它放在桌上。")
        turns[1]["speaker"] = "B"
        out = self.predict(turns)
        self.assertEqual(out["events"][0]["status"], "not_asserted")
        self.assertEqual(slots(out, 4), {"actor": [2, 4, 6], "theme": [0, 4, 6]})
        self.assertEqual(out["events"][0]["support"]["evidence"]["revision"], [[2, 0, 7]])
        turns[2]["speaker"] = "B"
        self.assertEqual(self.predict(turns)["events"][0]["status"], "asserted")

    def test_only_resolved_speech_edits_revise_assertions(self):
        for cue in ("不是机票，是车票。", "我取消了船票。", "撤回上一句吗？", "如果我撤回上一句呢？"):
            turns = dialogue("我订了船票。", cue)
            self.assertEqual(self.predict(turns)["events"][0]["status"], "asserted", cue)
        turns = dialogue("我买了茶壶。", "我买了茶壶。", "不是茶壶，是水杯。")
        self.assertEqual([e["status"] for e in self.predict(turns)["events"][:2]], ["asserted", "asserted"])
        turns = dialogue("我买了茶壶，不对，我买了水杯。")
        before, after = self.predict(turns)["events"]
        self.assertEqual(before["support"]["evidence"]["revision"], [[0, 6, 8]])
        self.assertEqual((before["status"], after["status"]), ("not_asserted", "asserted"))

    def test_withdrawal_also_invalidates_raw_links_to_the_replacement(self):
        turns = dialogue("小吴买了花瓶。", "口误，是小胡。", "我撤回上一句。", "他买了书。")
        self.assertEqual(slots(decode_dialogue(turns), 3)["actor"], [1, 4, 6])
        self.assertNotIn("actor", slots(self.predict(turns), 3))
        turns[2]["speaker"] = "B"
        self.assertEqual(slots(self.predict(turns), 3)["actor"], [1, 4, 6])

    def test_explicit_admission_of_error_can_be_clear_even_if_the_new_role_is_not(self):
        turns = dialogue("我买了花瓶。", "说错了，是小陈。", "我把它放在桌上。")
        out = self.predict(turns)
        self.assertEqual(out["events"][0]["support"]["stance"], "withdrawn")
        self.assertNotIn("theme", slots(out, 2))

    def test_placement_answer_reuses_a_paired_location_and_object_even_under_negation(self):
        turns = dialogue("🍂箱子里怎么有手套？", "小李放的，我没放。")
        turns[1]["speaker"] = "B"
        out = self.predict(turns)
        first, denial = out["events"]
        self.assertEqual((first["status"], denial["status"]), ("asserted", "not_asserted"))
        for event in (first, denial):
            inherited = {a["role"]: a["span"] for a in event["arguments"] if a["span"][0] == 0}
            self.assertEqual(inherited, {"location": [0, 2, 4], "theme": [0, 8, 10]})
            for role, span in inherited.items():
                self.assertTrue(any(c["predicate"] == event["predicate"] and c["role"] == role and c["span"] == span
                                    for c in out["argument_candidates"]))
        check_projection(project(out))

    def test_unrelated_or_overt_answer_cannot_borrow_the_whole_placement_pair(self):
        for reply in ("我没看。", "我放了衣服。", "我没放在桌上。", "换个话题，我没放。", "他问：“我没放吗？”"):
            turns = dialogue("🍂箱子里怎么有手套？", reply)
            turns[1]["speaker"] = "B"
            self.assertNotIn("location", slots(self.predict(turns), 1), reply)
        turns = dialogue("小陈说：", "箱子里怎么有手套？", "我没放。")
        turns[2]["speaker"] = "B"
        self.assertNotIn("location", slots(self.predict(turns), 2))

    def test_relative_question_supplies_object_while_answer_names_destination(self):
        for answer, location in (("🍀我放在了书架上。", [1, 6, 9]), ("我放进柜子了。", [1, 3, 5]),
                                 ("我没放进柜子。", [1, 4, 6])):
            with self.subTest(answer=answer):
                turns = dialogue("🌻老师借的相机呢？", answer)
                turns[1]["speaker"] = "B"
                original = proposition.decode(turns)
                self.assertEqual(slots(original, 1)["theme"], location)
                out = self.predict(turns)
                self.assertEqual(slots(out, 1), {**slots(original, 1), "theme": [0, 6, 8], "location": location})
                self.assertEqual(out["events"][1]["status"], original["events"][1]["status"])
                for arg in out["events"][1]["arguments"]:
                    self.assertEqual(arg["status"], out["events"][1]["status"])
                    if arg["role"] in ("theme", "location"):
                        self.assertTrue(any(c["predicate"] == out["events"][1]["predicate"]
                                            and c["role"] == arg["role"] and c["span"] == arg["span"]
                                            for c in out["argument_candidates"]))
                check_projection(project(out))

    def test_placement_reference_tracks_correction_and_withdrawal_without_copying_location(self):
        for cue, speaker, expected in (("嗯。", "A", [0, 3, 5]), ("不是相机，是手表。", "A", [2, 6, 8]),
                                       ("我撤回上一句。", "B", None)):
            turns = dialogue("你借的相机呢？", "我放在桌上了。", cue, "我把它拿出来了。")
            turns[1]["speaker"] = turns[3]["speaker"] = "B"
            turns[2]["speaker"] = speaker
            self.assertEqual(slots(self.predict(turns), 3).get("theme"), expected, cue)

    def test_placement_answer_requires_live_relative_clause_and_an_implicit_object(self):
        for question, reply in (("妈妈没买的花瓶呢？", "我放进柜子了。"),
                                ("小陈说：“妈妈买的花瓶呢？”", "我放进柜子了。"),
                                ("妈妈买的花瓶呢？", "我把水杯放进柜子了。"),
                                ("妈妈买的花瓶呢？", "我放进柜子了吗？"),
                                ("妈妈买的花瓶呢？", "小陈说：“我放进柜子了。”")):
            turns = dialogue(question, reply)
            turns[1]["speaker"] = "B"
            self.assertEqual(slots(self.predict(turns), 1), slots(proposition.decode(turns), 1), reply)
