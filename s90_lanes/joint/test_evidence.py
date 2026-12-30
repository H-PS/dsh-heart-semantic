from copy import deepcopy
import json
import unittest

from s90_integrated.schema import ContractError, validate_result, validate_span
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration.api import _result

from .evidence import (
    decode, decode_aligned, decode_alignment_pool, decode_composed, decode_composed_local,
    decode_local, decode_prior,
)


def dialogue(*texts):
    return [dict(speaker="AB"[i % 2], text=text) for i, text in enumerate(texts)]


class EvidenceTests(unittest.TestCase):
    def test_contract_and_upstream_scores(self):
        turns = dialogue("🎈小王把纸折成船。")
        before = deepcopy(turns)
        out = decode_local(turns)
        self.assertEqual(before, turns)
        validate_result(json.loads(json.dumps(out, allow_nan=False)), turns)
        check_projection(project(out))
        self.assertEqual(len(out["events"]), 1)
        event = out["events"][0]
        self.assertEqual(event["predicate"], [0, 6, 7])
        self.assertEqual({a["role"]: a["span"] for a in event["arguments"]},
                         {"actor": [0, 2, 4], "theme": [0, 5, 6], "result": [0, 8, 9]})
        for field in ("events", "candidates", "argument_candidates", "entities", "triples"):
            for item in out[field]:
                self.assertIn("provenance", item)
                self.assertTrue(0 <= item["confidence"] <= 1)
                if "span" in item:
                    validate_span(item["span"], turns)
        candidate = next(c for c in out["candidates"] if c["predicate"] == event["predicate"])
        self.assertIn("fusion:boundary", candidate["evidence"])
        self.assertIn("boundary_confidence", candidate)
        self.assertGreater(candidate["joint_confidence"], candidate["confidence"])
        self.assertGreater(len(candidate["readings"]), 1)

    def test_role_evidence_changes_a_head_decision_without_changing_proposals(self):
        turns = dialogue("小齐把木头削成圆柱。")
        prior, joint = decode_prior(turns), decode_local(turns)
        def pool(out):
            return [(c["predicate"], c["confidence"], c["evidence"]) for c in out["candidates"]]
        self.assertEqual(pool(prior), pool(joint))
        self.assertIn("削", [e["lemma"] for e in joint["events"]])
        self.assertNotEqual([e["predicate"] for e in prior["events"]],
                            [e["predicate"] for e in joint["events"]])

    def test_negation_quotation_and_non_event(self):
        self.assertEqual(decode_local(dialogue("嗯……", "啊？"))["events"], [])
        out = decode_local(dialogue("小兰说：“我没买花。”"))
        event = next(e for e in out["events"] if e["lemma"] == "买")
        self.assertTrue(event["negated"])
        self.assertTrue(event["quoted"])
        self.assertEqual(event["source"], "reported")
        self.assertFalse(event["memory_eligible"])
        self.assertNotEqual(event["status"], "asserted")

    def test_preserve_conjuncts_and_source_bound_alternatives(self):
        turns = dialogue("小刘买了苹果，小赵买了香蕉。")
        result = decode_local(turns)
        self.assertEqual([e["lemma"] for e in result["events"]], ["买", "买"])
        for event in result["events"]:
            for a in event["arguments"]:
                self.assertTrue(any(c["predicate"] == event["predicate"] and c["role"] == a["role"]
                                    and c["span"] == a["span"] for c in result["argument_candidates"]))
                self.assertIn("evidence", a)

    def test_coordination_keeps_both_heads_and_separate_objects(self):
        out = decode_local(dialogue("🎈小林买了书又买了笔。"))
        self.assertEqual([e["predicate"] for e in out["events"]], [[0, 4, 5], [0, 8, 9]])
        self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "theme"],
                         [[0, 6, 7], [0, 10, 11]])

    def test_shared_destination_licenses_both_serial_events(self):
        out = decode_local(dialogue("我去书店买书。"))
        self.assertEqual([e["lemma"] for e in out["events"]], ["去", "买"])
        self.assertEqual([t["span"] for t in out["triples"] if t["role"] == "location"],
                         [[0, 2, 4], [0, 2, 4]])

    def test_turn_prefix_independent_of_lattice_budget(self):
        turns = dialogue(*(["小明在学校附近买了三袋青苹果。"] * 46))
        short = decode_local(turns[:1])
        long = decode_local(turns)
        for field in ("events", "candidates", "argument_candidates"):
            self.assertEqual([x for x in long[field] if x["predicate"][0] == 0], short[field])

    def test_deferred_action_keeps_temporal_span(self):
        turns = dialogue("🎈小禾晚点再去书店。")
        out = decode_local(turns)
        self.assertEqual([e["lemma"] for e in out["events"]], ["去"])
        self.assertEqual({a["role"]: a["span"] for a in out["triples"]},
                         {"actor": [0, 2, 4], "time": [0, 4, 6], "location": [0, 8, 10]})
        self.assertFalse(out["events"][0]["memory_eligible"])

    def test_predicative_suffixes_do_not_turn_into_objects(self):
        out = decode_local(dialogue("我用剪刀剪一下呗。"))
        self.assertEqual([e["lemma"] for e in out["events"]], ["剪"])
        self.assertEqual({a["role"] for a in out["triples"]}, {"actor", "instrument"})
        out = decode_local(dialogue("窗户亮晶晶的。"))
        self.assertEqual([e["lemma"] for e in out["events"]], ["亮晶晶"])
        self.assertEqual([(a["role"], a["span"]) for a in out["triples"]], [("theme", [0, 0, 2])])


class CompositionTests(unittest.TestCase):
    def test_ablation_keeps_upstream_lattice_and_drops_all_ancestry(self):
        turns = dialogue("我扭伤了脚。", "还疼吗？")
        local, full = decode_composed_local(turns), decode_composed(turns)
        self.assertTrue(any("antecedent" in a for a in full["triples"]))
        self.assertFalse(any("antecedent" in a for a in local["argument_candidates"]))
        self.assertNotEqual(local["provenance"]["route"], full["provenance"]["route"])
        for key in ("predicate", "confidence", "boundary_confidence", "evidence"):
            self.assertEqual([c[key] for c in local["candidates"]], [c[key] for c in full["candidates"]])

    def test_result_selects_a_marked_patient_even_if_it_looks_like_time(self):
        turns = dialogue("🎈小吴昨天把周三改成周六。")
        out = decode_composed(turns)
        check_projection(project(out))
        self.assertEqual([e["lemma"] for e in out["events"]], ["改"])
        self.assertEqual({a["role"]: a["span"] for a in out["triples"]},
                         dict(actor=[0, 2, 4], time=[0, 4, 6], theme=[0, 7, 9], result=[0, 11, 13]))
        self.assertIn(("time", [0, 7, 9]), [(a["role"], a["span"])
                      for a in out["argument_candidates"] if a["predicate"] == [0, 9, 10]])

    def test_compound_uses_affected_object_without_swallowing_verb_stem(self):
        turns = dialogue("你给手机充电了吗？")
        out = decode_composed(turns)
        self.assertEqual([e["lemma"] for e in out["events"]], ["充电"])
        self.assertEqual({a["role"]: a["span"] for a in out["triples"]},
                         dict(actor=[0, 0, 1], theme=[0, 2, 4]))
        self.assertFalse(out["events"][0]["memory_eligible"])
        self.assertTrue(any(a["role"] == "recipient" and a["span"] == [0, 2, 4]
                            for a in out["argument_candidates"]))
        out = decode_composed(dialogue("小雨给妈妈寄书了。"))
        self.assertEqual({a["role"]: a["span"] for a in out["triples"]},
                         dict(actor=[0, 0, 2], recipient=[0, 3, 5], theme=[0, 6, 7]))

    def test_predicative_reduplication_cannot_supply_its_own_object(self):
        turns = dialogue("小雨怎么湿淋淋的？")
        out = decode_composed(turns)
        self.assertEqual([e["lemma"] for e in out["events"]], ["湿淋淋"])
        self.assertEqual([(a["role"], a["span"]) for a in out["triples"]], [("theme", [0, 0, 2])])
        def upstream(result):
            return [(c["predicate"], c["confidence"], c["boundary_confidence"])
                    for c in result["candidates"]]
        self.assertEqual(upstream(out), upstream(decode(turns)))

    def test_prohibition_requires_an_object_and_cannot_be_asserted(self):
        turns = dialogue("🎈别推我！")
        out = decode_composed(turns)
        self.assertEqual([e["lemma"] for e in out["events"]], ["推"])
        self.assertEqual([(a["role"], a["span"]) for a in out["triples"]], [("theme", [0, 4, 5])])
        event = out["events"][0]
        self.assertFalse(event["memory_eligible"])
        self.assertTrue(event["negated"])
        self.assertNotEqual(event["status"], "asserted")

    def test_state_patient_controls_recipient_and_resultative_without_relay(self):
        turns = dialogue("🎈地毯怎么湿淋淋的？", "我给它擦了灰。", "晾干了吗？")
        out = decode_composed(turns)
        check_projection(project(out))
        self.assertEqual([e["lemma"] for e in out["events"]], ["湿淋淋", "擦", "晾干"])
        state, action, change = out["events"]
        self.assertEqual({a["role"]: a["span"] for a in action["arguments"]},
                         dict(actor=[1, 0, 1], recipient=[0, 2, 4], theme=[1, 5, 6]))
        self.assertEqual([(a["role"], a["span"]) for a in change["arguments"]],
                         [("theme", [0, 2, 4])])
        for event in (action, change):
            self.assertTrue(event["unresolved"])
            self.assertFalse(event["memory_eligible"])
            arg, = [a for a in event["arguments"] if "antecedent" in a]
            self.assertEqual(arg["antecedent"]["predicate"], state["predicate"])
            self.assertEqual(arg["antecedent"]["role"], "theme")
            self.assertEqual(arg["antecedent"]["confidence"], state["confidence"])

    def test_distinct_state_bearers_do_not_collapse_into_one_referent(self):
        turns = dialogue("窗户湿淋淋的。", "地毯湿淋淋的。", "我给它擦了灰。")
        out = decode_composed(turns)
        action = out["events"][-1]
        self.assertEqual(action["lemma"], "擦")
        self.assertTrue(all(a["span"][0] == 2 for a in action["arguments"]))
        self.assertFalse(action["memory_eligible"])
        self.assertEqual({a["span"][0] for a in out["argument_candidates"]
                          if a["predicate"] == action["predicate"] and a["role"] == "recipient"},
                         {0, 1, 2})

    def test_optional_adverb_does_not_break_a_resolved_state_link(self):
        turns = dialogue("窗户湿淋淋的。", "我刚给它擦了灰。", "晾干了吗？")
        event = decode_composed(turns)["events"][-1]
        self.assertEqual(event["lemma"], "晾干")
        self.assertEqual(event["arguments"][0]["antecedent"]["span"], [0, 0, 2])

    def test_change_does_not_bypass_an_intervening_topic_or_local_np(self):
        for tail in [("衣服晾干了吗？",), ("我给小林擦了灰。",), ("换个话题。", "晾干了吗？"),
                     ("我去书店了。", "晾干了吗？")]:
            with self.subTest(tail=tail):
                out = decode_composed(dialogue("地毯湿淋淋的。", *tail))
                self.assertFalse(any(a["span"][0] == 0 and a["predicate"][0] == len(tail)
                                     for a in out["triples"]))

    def test_verbal_measure_answers_a_topic_question_and_keeps_the_addressee(self):
        turns = dialogue("🎈那本小说你读过吗？", "读了一遍。", "请把猫改成狗。")
        out = decode_composed(turns)
        check_projection(project(out))
        question, answer, request = out["events"]
        self.assertEqual({a["role"]: a["span"] for a in answer["arguments"]},
                         dict(actor=[0, 6, 7], theme=[0, 2, 6]))
        self.assertIn([1, 2, 4], [a["span"] for a in out["argument_candidates"]
                                  if a["predicate"] == answer["predicate"] and a["role"] == "theme"])
        self.assertEqual({a["role"]: a["span"] for a in request["arguments"]},
                         dict(actor=[0, 6, 7], theme=[2, 2, 3], result=[2, 5, 6]))
        actor, = [a for a in request["arguments"] if a["role"] == "actor"]
        self.assertEqual(actor["antecedent"]["predicate"], question["predicate"])
        self.assertFalse(request["memory_eligible"])

    def test_nominal_measure_and_other_speakers_do_not_license_substitution(self):
        turns = dialogue("那张图你看过吗？", "看了一幅画。", "请把纸折成船。")
        for speaker in ("B", "C"):
            turns[2]["speaker"] = speaker
            _, answer, request = decode_composed(turns)["events"]
            self.assertIn([1, 2, 5], [a["span"] for a in answer["arguments"] if a["role"] == "theme"])
            self.assertFalse(any(a["span"][0] < 2 for a in request["arguments"]))

    def test_measure_does_not_replace_an_overt_first_person_subject(self):
        turns = dialogue("那张图你看过吗？", "我看了一眼。")
        out = decode_composed(turns)
        self.assertEqual({a["role"]: a["span"] for a in out["events"][-1]["arguments"]},
                         dict(actor=[1, 0, 1], theme=[0, 0, 3]))

    def test_modal_homograph_is_part_of_place_at_both_ends_of_control(self):
        turns = dialogue("🎈小林想借会场。", "馆长没让用。")
        out = decode_composed(turns)
        self.assertEqual([e["lemma"] for e in out["events"]], ["借", "用"])
        self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "theme"],
                         [[0, 6, 8], [0, 6, 8]])
        self.assertEqual(out["events"][1]["arguments"][1]["antecedent"]["span"], [0, 6, 8])

    def test_denied_control_selects_the_embedded_action_and_original_pair(self):
        turns = dialogue("小林想看电影。", "老师不让看。")
        before = deepcopy(turns)
        out = decode_composed(turns)
        self.assertEqual(turns, before)
        plan, denial = out["events"]
        self.assertEqual(denial["predicate"], [1, 4, 5])
        self.assertEqual({a["role"]: a["span"] for a in denial["arguments"]},
                         dict(actor=[0, 0, 2], theme=[0, 4, 6]))
        self.assertEqual(plan["factuality"], "possible")
        self.assertTrue(denial["negated"])
        self.assertFalse(denial["memory_eligible"])
        for a in denial["arguments"]:
            self.assertEqual(a["antecedent"]["predicate"], plan["predicate"])

    def test_control_requires_a_local_gap_and_a_live_matching_plan(self):
        for tail in [("馆长不让他用。",), ("馆长不让用电话。",), ("馆长不让去。",),
                     ("馆长不让吃。",), ("算了。", "馆长不让用。"), ("馆长说：“不让用。”",)]:
            with self.subTest(tail=tail):
                out = decode_composed(dialogue("小林想借相机。", *tail))
                self.assertFalse(any(a["span"][0] == 0 and a["predicate"][0] == len(tail)
                                     for a in out["argument_candidates"]))

    def test_location_licenses_both_events_even_with_a_nested_verb(self):
        for place in ("车站", "楼上", "超市", "会议室"):
            with self.subTest(place=place):
                turns = dialogue(f"🎈我去{place}买书。")
                out = decode_composed(turns)
                check_projection(project(out))
                self.assertEqual([e["lemma"] for e in out["events"]], ["去", "买"])
                self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "location"],
                                 [[0, 4, 4 + len(place)]] * 2)
                pool = {(tuple(a["predicate"]), a["role"], tuple(a["span"]))
                        for a in out["argument_candidates"]}
                for a in out["triples"]:
                    self.assertIn((tuple(a["predicate"]), a["role"], tuple(a["span"])), pool)
                self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "theme"],
                                 [[0, 5 + len(place), 6 + len(place)]])

    def test_no_serial_action_inside_a_terminal_location(self):
        for place in ("楼上", "北站"):
            out = decode_composed(dialogue(f"我去{place}。"))
            self.assertEqual([e["lemma"] for e in out["events"]], ["去"])
            self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "location"],
                             [[0, 2, 4]])

    def test_eventive_instrument_opens_its_own_frame_but_object_does_not(self):
        out = decode_composed(dialogue("我打车花了三十元。"))
        self.assertEqual([e["lemma"] for e in out["events"]], ["打车", "花"])
        self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "actor"], [[0, 0, 1]] * 2)
        self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "theme"], [[0, 5, 8]])
        self.assertFalse(any(a["role"] == "instrument" for a in out["triples"]))
        out = decode_composed(dialogue("我拿剪刀剪了布。"))
        self.assertEqual([e["lemma"] for e in out["events"]], ["剪"])
        self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "instrument"], [[0, 2, 4]])

    def test_denied_path_does_not_assert_the_dependent_or_seed_another_event(self):
        out = decode_composed(dialogue("我没去车站买票，明天再去。"))
        self.assertEqual([e["lemma"] for e in out["events"][:2]], ["去", "买"])
        motion, action = out["events"][:2]
        self.assertTrue(motion["negated"])
        self.assertEqual(action["factuality"], "not_asserted")
        self.assertFalse(action["memory_eligible"])
        self.assertFalse(any("antecedent" in a for a in out["triples"]))

    def test_internal_place_boundary_cannot_absorb_a_companion(self):
        out = decode_composed(dialogue("我去书店和小林买书。"))
        self.assertFalse(any("serial" in c for c in out["candidates"]))

    def test_new_case_marker_reopens_the_action_after_a_destination(self):
        for relative in ("奶奶", "外婆"):
            with self.subTest(relative=relative):
                turns = dialogue(relative + "感冒了。", "我去书店给她买书。")
                out = decode_composed(turns)
                check_projection(project(out))
                self.assertEqual([e["lemma"] for e in out["events"]], ["感冒", "去", "买"])
                _, motion, purchase = out["events"]
                self.assertEqual({a["role"]: a["span"] for a in motion["arguments"]},
                                 dict(actor=[1, 0, 1], location=[1, 2, 4]))
                self.assertEqual({a["role"]: a["span"] for a in purchase["arguments"]},
                                 dict(actor=[1, 0, 1], recipient=[0, 0, 2], theme=[1, 7, 8]))
                self.assertFalse(purchase["memory_eligible"])

    def test_condition_question_uses_the_original_person_not_the_injured_part(self):
        for question, word in [("好点没？", "好"), ("还疼吗？", "疼"), ("好点了吗？", "好")]:
            with self.subTest(question=question):
                turns = dialogue("🎈昨天我在公园摔倒了，扭伤了脚。", question)
                out = decode_composed(turns)
                first, injury, follow = out["events"]
                self.assertEqual(follow["lemma"], word)
                self.assertEqual([(a["role"], a["span"]) for a in follow["arguments"]],
                                 [("experiencer", [0, 4, 5])])
                arg = follow["arguments"][0]
                self.assertEqual(arg["antecedent"]["predicate"], first["predicate"])
                self.assertNotEqual(arg["antecedent"]["predicate"], injury["predicate"])
                self.assertFalse(follow["memory_eligible"])
                self.assertEqual(follow["factuality"], "unknown")

    def test_condition_requires_a_person_and_agreeing_perspective(self):
        for turns in [dialogue("我买了手表。", "好点没？"), dialogue("我扭伤了脚。", "喝点没？"),
                      dialogue("我扭伤了脚。", "小张还疼吗？"), dialogue("我没扭伤脚。", "还疼吗？"),
                      dialogue("我扭伤了脚。", "换个话题。", "还疼吗？")]:
            self.assertFalse(any(a["span"][0] < a["predicate"][0] for a in decode_composed(turns)["triples"]))

    def test_experiencer_can_be_actor_of_followup_without_a_name_dictionary(self):
        out = decode_composed(dialogue("外婆昨晚感冒了。", "又吃药了？"))
        follow = out["events"][-1]
        self.assertEqual({a["role"]: a["span"] for a in follow["arguments"]},
                         dict(actor=[0, 0, 2], theme=[1, 2, 3]))
        actor, = [a for a in follow["arguments"] if a["role"] == "actor"]
        self.assertEqual(actor["antecedent"]["role"], "experiencer")
        self.assertFalse(follow["memory_eligible"])


class AlignmentTests(unittest.TestCase):
    def test_aspect_trace_passes_integration_without_reconstructing_the_cue(self):
        turns = dialogue("🎈小林去了书店。", "我明天也去。")
        decoded = decode_aligned(turns)
        checked = _result(deepcopy(decoded), turns)
        self.assertEqual(checked, decoded)
        first, reply = checked["events"]
        trace = first["attribution"]
        self.assertEqual(trace["cues"]["aspect"], "perfective")
        self.assertEqual(trace["evidence"]["aspect"], [[0, 5, 6]])
        self.assertFalse(reply["memory_eligible"])
        trace["cues"]["aspect"] = "prospective"
        with self.assertRaisesRegex(ContractError, "aspect differs"):
            _result(checked, turns)

    def test_alignment_ablation_holds_proposals_fixed_before_decision(self):
        for texts in [("你去书店买书。", "不是车站吗？"), ("小王买了衣服吗？", "他说没有。"),
                      ("你洗了毛衣吗？", "没，下个月再洗。")]:
            with self.subTest(texts=texts):
                turns = dialogue(*texts)
                pool, joint = decode_alignment_pool(turns), decode_aligned(turns)
                self.assertNotEqual(pool["provenance"]["route"], joint["provenance"]["route"])
                for result in (pool, joint):
                    check_projection(project(result))
                    validate_result(json.loads(json.dumps(result, allow_nan=False)), turns)
                for key in ("predicate", "confidence", "boundary_confidence", "evidence"):
                    self.assertEqual([c[key] for c in pool["candidates"]], [c[key] for c in joint["candidates"]])
                for key in ("predicate", "role", "span", "confidence", "evidence"):
                    self.assertEqual([a[key] for a in pool["argument_candidates"]],
                                     [a[key] for a in joint["argument_candidates"]])
                a, = [c for c in pool["candidates"] if "alignment" in c]
                b, = [c for c in joint["candidates"] if "alignment" in c]
                for left, right in zip(a["alignment"]["anchors"], b["alignment"]["anchors"], strict=True):
                    self.assertEqual(left["provenance"], pool["provenance"])
                    self.assertEqual(right["provenance"], joint["provenance"])
                    self.assertEqual(dict(left, provenance=joint["provenance"]), right)
                self.assertGreater(b["joint_confidence"], a["joint_confidence"])
                self.assertEqual(b["predicate"], joint["events"][-1]["predicate"])
                self.assertTrue(b["alignment"]["selected"])
                if a["predicate"] not in [e["predicate"] for e in pool["events"]]:
                    self.assertFalse(a["alignment"]["selected"])

    def test_reschedule_reopens_subject_and_time_as_one_reading(self):
        for question, reply, word, time in [
                ("你洗了毛衣吗？", "没，下个月再洗。", "洗", [1, 2, 5]),
                ("你给汽车打蜡了没？", "没呢，月末再弄。", "弄", [1, 3, 5]),
                ("你看过这本书吗？", "🎈下周再看。", "看", [1, 2, 4])]:
            with self.subTest(reply=reply):
                turns = dialogue(question, reply)
                out = decode_aligned(turns)
                check_projection(project(out))
                first, answer = out["events"]
                self.assertEqual(answer["lemma"], word)
                original = {a["role"]: a["span"] for a in first["arguments"]}
                self.assertEqual({a["role"]: a["span"] for a in answer["arguments"]},
                                 dict(original, time=time))
                self.assertFalse(answer["memory_eligible"])
                self.assertEqual(answer["factuality"], "possible")
                self.assertTrue(any(a["role"] == "actor" and a["span"] == time
                                    for a in out["argument_candidates"]))
                for a in answer["arguments"]:
                    if a["role"] != "time":
                        self.assertEqual(a["antecedent"]["predicate"], first["predicate"])

    def test_reschedule_keeps_an_overt_reply_subject(self):
        out = decode_aligned(dialogue("你洗了毛衣吗？", "没呢，我月底再洗。"))
        answer = out["events"][-1]
        self.assertEqual({a["role"]: a["span"] for a in answer["arguments"]},
                         dict(actor=[1, 3, 4], time=[1, 4, 6], theme=[0, 3, 5]))

    def test_a_head_across_a_pause_cannot_split_the_calendar_adjunct(self):
        turns = dialogue("你洗了毛衣吗？", "还没，下星期再洗。")
        old, out = decode_composed(turns), decode_aligned(turns)
        self.assertEqual([c["predicate"] for c in old["candidates"]],
                         [c["predicate"] for c in out["candidates"]])
        question, answer = out["events"]
        self.assertEqual({a["role"]: a["span"] for a in answer["arguments"]},
                         dict(actor=[0, 0, 1], theme=[0, 3, 5], time=[1, 3, 6]))
        self.assertEqual(answer["lemma"], question["lemma"])
        original = decode_aligned(dialogue("先去书店再去车站。"))
        self.assertEqual([e["lemma"] for e in original["events"]], ["去", "去"])

    def test_reschedule_requires_a_matching_gap_and_participants(self):
        for reply in ("没呢，小王再洗。", "没呢，月底再洗床单。", "没呢，月底再休息。", "月底再买吗？",
                      "小林下班，月底再洗。", "如果有空，月底再洗。"):
            with self.subTest(reply=reply):
                out = decode_aligned(dialogue("你洗了毛衣吗？", reply))
                self.assertFalse(any("alignment" in c for c in out["candidates"]))
        group = dialogue("嗯。", "你洗了毛衣吗？", "没呢，月底再弄。")
        group[-1]["speaker"] = "C"
        self.assertFalse(any("alignment" in c for c in decode_aligned(group)["candidates"]))
        unrelated = decode_aligned(dialogue("你洗了毛衣吗？", "小林下班，月底再洗。"))
        self.assertFalse(any(t["predicate"][0] == 1 and t["span"][0] == 0 for t in unrelated["triples"]))

    def test_reported_polar_answer_verifies_both_original_spans(self):
        turns = dialogue("🎈小柳昨晚感冒了。", "又喝冰水了？", "她说没有。")
        out = decode_aligned(turns)
        check_projection(project(out))
        first, question, denial = out["events"]
        self.assertEqual(denial["lemma"], "没有")
        self.assertTrue(denial["negated"] and denial["quoted"])
        self.assertEqual(denial["source"], "reported")
        self.assertEqual(denial["source_span"], [0, 2, 4])
        self.assertEqual(denial["attribution"]["evidence"]["reporter_mention"], [[2, 0, 1]])
        self.assertEqual(denial["factuality"], "not_asserted")
        self.assertFalse(denial["memory_eligible"])
        args = {a["role"]: a for a in denial["arguments"]}
        self.assertEqual(set(args), {"actor", "theme"})
        for role, span, source in [("actor", [0, 2, 4], first), ("theme", [1, 2, 4], question)]:
            item = args[role]
            self.assertEqual(item["span"], span)
            self.assertEqual(item["antecedent"]["span"], span)
            self.assertEqual(item["antecedent"]["predicate"], source["predicate"])
            self.assertEqual(item["antecedent"]["confidence"], source["confidence"])
            self.assertTrue(any(t["predicate"] == denial["predicate"] and t["span"] == span
                                and t["role"] == role for t in out["argument_candidates"]))
        self.assertEqual(args["actor"]["antecedent"]["role"], "experiencer")
        self.assertEqual(question["factuality"], "unknown")

    def test_direct_question_can_supply_a_whole_reported_answer(self):
        turns = dialogue("小王买了衣服吗？", "他说没有。", "她说没有。")
        out = decode_aligned(turns)
        event, = [e for e in out["events"] if e["predicate"][0] == 1]
        self.assertEqual(event["lemma"], "没有")
        self.assertEqual({a["role"]: a["span"] for a in event["arguments"]},
                         {"actor": [0, 0, 2], "theme": [0, 4, 6]})
        self.assertFalse(any("alignment" in c for c in out["candidates"] if c["predicate"][0] == 2))

    def test_report_boundary_is_not_part_of_a_subject_or_destination(self):
        turns = dialogue("小王买了衣服吗？", "她回答没有。")
        out = decode_aligned(turns)
        event = out["events"][-1]
        self.assertEqual(event["lemma"], "没有")
        self.assertEqual(event["source_span"], [0, 0, 2])
        self.assertTrue(event["negated"] and event["quoted"])
        self.assertTrue(all(a["span"][0] == 0 for a in event["arguments"]))
        self.assertIn([1, 1, 3], [c["predicate"] for c in out["candidates"]])

    def test_polar_answer_cannot_escape_its_question_or_report_scope(self):
        for texts in [("你买了衣服吗？", "他说没有。"), ("小王买了衣服。", "他说没有。"),
                      ("小王买了衣服吗？", "他说没有钱。"), ("小王买了衣服吗？", "如果他说没有。"),
                      ("小王买了衣服吗？", "她说没有？"), ("他买了衣服吗？", "她说没有。"),
                      ("小王买了衣服吗？", "嗯。", "她说没有。"), ("小王喝牛奶还是豆浆？", "她说没有。"),
                      ("小王给小陈买了衣服吗？", "她说没有。"), ("小王买了衣服吗？", "她没说没有。"),
                      ("小王没买衣服吗？", "他说没有。"), ("小王买了衣服吗？", "她说没有买。")]:
            with self.subTest(texts=texts):
                out = decode_aligned(dialogue(*texts))
                self.assertFalse(any("alignment" in c for c in out["candidates"]))

    def test_confirmation_replaces_a_slot_without_copying_a_referent(self):
        turns = dialogue("🎈你去书店买书。", "不是车站吗？")
        before = deepcopy(turns)
        old, out = decode_composed(turns), decode_aligned(turns)
        self.assertEqual(turns, before)
        check_projection(project(out))
        for key in ("predicate", "confidence", "boundary_confidence", "evidence"):
            self.assertEqual([c[key] for c in old["candidates"]], [c[key] for c in out["candidates"]])
        event = out["events"][-1]
        self.assertEqual(event["lemma"], "不是")
        self.assertEqual(event["factuality"], "unknown")
        self.assertFalse(event["memory_eligible"] or event["negated"])
        arg, = event["arguments"]
        self.assertEqual((arg["role"], arg["span"]), ("location", [1, 2, 4]))
        self.assertNotIn("antecedent", arg)
        candidate = next(c for c in out["candidates"] if c["predicate"] == event["predicate"])
        link = candidate["alignment"]
        self.assertEqual(link["relation"], "contrast")
        self.assertEqual(link["anchors"][0]["span"], [0, 4, 6])
        self.assertGreater(link["anchors"][0]["confidence"], 0)
        self.assertIn({"theme": [1, 2, 4]}, [r["roles"] for r in candidate["readings"]])
        self.assertEqual(candidate["readings"][0]["roles"], {"location": [1, 2, 4]})

    def test_temporal_confirmation_aligns_with_time_only(self):
        turns = dialogue("你周三去书店。", "不是周六吗？")
        event = decode_aligned(turns)["events"][-1]
        self.assertEqual(event["lemma"], "不是")
        self.assertEqual([(a["role"], a["span"]) for a in event["arguments"]], [("time", [1, 2, 4])])

    def test_case_marker_can_introduce_either_time_or_place(self):
        for noun, role, old in [("车站", "location", [0, 4, 6]), ("周六", "time", [0, 1, 3])]:
            with self.subTest(noun=noun):
                turns = dialogue("你周三去书店。", f"不是在{noun}吗？")
                out = decode_aligned(turns)
                event = out["events"][-1]
                self.assertEqual(event["lemma"], "不是")
                self.assertFalse(event["memory_eligible"] or event["negated"])
                arg, = event["arguments"]
                self.assertEqual((arg["role"], arg["span"]), (role, [1, 3, 5]))
                link, = [c["alignment"] for c in out["candidates"] if "alignment" in c]
                anchor, = link["anchors"]
                self.assertEqual((anchor["role"], anchor["span"]), (role, old))
                self.assertEqual(anchor["provenance"], out["events"][0]["provenance"])
        for text in ("不是在看书吗？", "不是去学校吗？", "不是在等车吗？"):
            out = decode_aligned(dialogue("你周三去书店。", text))
            self.assertFalse(any("alignment" in c for c in out["candidates"]))

    def test_multiple_distinct_places_remain_candidates(self):
        out = decode_aligned(dialogue("小明去书店，又去车站。", "不是学校吗？"))
        candidate = next(c for c in out["candidates"] if c["predicate"] == [1, 0, 2])
        self.assertTrue(candidate["ambiguous_source"])
        self.assertEqual([a["span"] for a in candidate["alignment"]["anchors"]],
                         [[0, 3, 5], [0, 8, 10]])
        self.assertFalse(any(t["span"][0] == 0 and t["predicate"][0] == 1 for t in out["triples"]))

    def test_confirmation_requires_adjacent_unscoped_compatible_focus(self):
        for prefix in [("小李没去书店。",), ("小李说：“我去书店。”",), ("如果我去书店。",),
                       ("小李去书店。", "嗯。"), ("小李买了相机。",)]:
            with self.subTest(prefix=prefix):
                out = decode_aligned(dialogue(*prefix, "不是学校吗？"))
                self.assertFalse(any("alignment" in c for c in out["candidates"]))
        turns = dialogue("小李去书店。", "不是学校吗？")
        turns[1]["speaker"] = "A"
        self.assertFalse(any("alignment" in c for c in decode_aligned(turns)["candidates"]))


class AntecedentTests(unittest.TestCase):
    def test_author_retraction_reaches_arguments_and_original_claim(self):
        turns = dialogue("我买了花。", "撤回上一句。")
        turns[1]["speaker"] = "A"
        out = decode(turns)
        event = out["events"][0]
        self.assertTrue(event["retracted"])
        self.assertFalse(event["memory_eligible"])
        self.assertEqual(event["status"], "not_asserted")
        self.assertEqual(event["revision_provenance"]["span"], [1, 0, 6])
        for item in [*event["arguments"], *out["triples"], *out["entities"]]:
            if item["span"][0] == 0:
                self.assertEqual(item["status"], "not_asserted")
        self.assertFalse(any(a["span"][0] == 0 for a in out["argument_candidates"]
                             if a["predicate"][0] == 1))

    def test_neither_other_speaker_nor_quoted_edit_retracts_source(self):
        turns = dialogue("我买了花。", "我说错了。")
        quoted = dialogue("我买了花。", "小吴说：“我说错了。”")
        quoted[-1]["speaker"] = "A"
        for t in (turns, quoted):
            out = decode(t)
            self.assertEqual(out["events"][0]["status"], "asserted")
            self.assertTrue(out["events"][0]["memory_eligible"])
            self.assertNotIn("retracted", out["events"][0])
            self.assertFalse(any(e["memory_eligible"] for e in out["events"][1:]))

    def test_property_question_binds_nominal_head_without_quantity_or_agent(self):
        turns = dialogue("🎈我买了两箱葡萄。", "酸吗？")
        event = decode(turns)["events"][-1]
        self.assertEqual(event["lemma"], "酸")
        self.assertEqual([(a["role"], a["span"]) for a in event["arguments"]],
                         [("theme", [0, 7, 9])])
        self.assertEqual(event["arguments"][0]["antecedent"]["span"], [0, 5, 9])
        self.assertFalse(event["memory_eligible"])

    def test_new_overt_theme_cannot_inherit_old_quantity(self):
        turns = dialogue("我买了两箱葡萄。", "她买了新书。")
        event = decode(turns)["events"][-1]
        self.assertEqual([a["span"] for a in event["arguments"] if a["role"] == "theme"],
                         [[1, 3, 5]])
    def test_two_gaps_take_one_whole_source_reading(self):
        turns = dialogue("🎈小林修了手表。", "他把它修好了。")
        output = decode(turns)
        check_projection(project(output))
        event = output["events"][-1]
        self.assertEqual(event["predicate"][0], 1)
        self.assertEqual({a["role"]: a["span"] for a in event["arguments"]},
                         {"actor": [0, 2, 4], "theme": [0, 6, 8]})
        for arg in event["arguments"]:
            self.assertEqual(arg["antecedent"]["predicate"], [0, 4, 5])
            self.assertGreater(arg["antecedent"]["confidence"], 0)
            self.assertIn("provenance", arg["antecedent"])
        self.assertFalse(event["memory_eligible"])

    def test_ambiguous_antecedents_remain_candidates(self):
        turns = dialogue("小王买了相机。", "小李买了雨伞。", "他又买了彩笔。")
        out = decode(turns)
        event = out["events"][-1]
        self.assertEqual(event["predicate"][0], 2)
        self.assertEqual(event["status"], "unknown")
        self.assertFalse(event["memory_eligible"])
        self.assertTrue(all(a["span"][0] == 2 for a in event["arguments"]))
        self.assertEqual({a["span"][0] for a in out["argument_candidates"]
                          if a["predicate"] == event["predicate"] and a["role"] == "actor"},
                         {0, 1, 2})

    def test_same_clause_chain_shares_subject_time_and_place(self):
        turns = dialogue("昨天小刘在公园摔倒了，扭伤了脚。")
        out = decode(turns)
        second = out["events"][1]
        self.assertEqual({a["role"]: a["span"] for a in second["arguments"]},
                         {"actor": [0, 2, 4], "location": [0, 5, 7], "time": [0, 0, 2],
                          "theme": [0, 14, 15]})

    def test_question_answer_is_not_a_speaker_identity_assertion(self):
        turns = dialogue("你洗了毛衣吗？", "洗了。")
        out = decode(turns)
        event = out["events"][-1]
        self.assertEqual({a["role"]: a["span"] for a in event["arguments"]},
                         {"actor": [0, 0, 1], "theme": [0, 3, 5]})
        self.assertEqual(event["status"], "unknown")
        self.assertFalse(event["memory_eligible"])

    def test_third_person_cannot_rebind_to_a_dialogue_participant(self):
        for speaker in ("你", "我"):
            turns = dialogue(speaker + "洗了毛衣吗？", "他洗了裤子。")
            event = decode(turns)["events"][-1]
            self.assertEqual(event["predicate"][0], 1)
            self.assertTrue(all(a["span"][0] == 1 for a in event["arguments"]))

    def test_unrelated_answer_does_not_import_a_question_object(self):
        out = decode(dialogue("今晚一起吃烤鱼吗？", "我得加班。"))
        self.assertTrue(any(e["lemma"] == "加班" for e in out["events"]))
        self.assertFalse(any(t["span"][0] < t["predicate"][0] for t in out["triples"]))

    def test_no_relay_or_group_addressee_inference(self):
        turns = dialogue("小王买了相机。", "他买了水果。", "他又买了彩笔。")
        out = decode(turns)
        self.assertTrue(any("antecedent" in a for a in out["triples"]))
        for a in out["triples"]:
            if "antecedent" in a:
                self.assertEqual(a["span"][0], a["antecedent"]["predicate"][0])
        group = dialogue("嗯。", "你洗了毛衣吗？", "洗了。")
        group[-1]["speaker"] = "C"
        self.assertFalse(any(t["role"] == "actor" and t["span"][0] == 1
                             for t in decode(group)["events"][-1]["arguments"]))

    def test_history_stops_at_scope_edit_topic_and_distance_boundaries(self):
        for prefix in [("小兰说：“小林修了手表。”",), ("小林没修手表。",),
                       ("如果小林修了手表。",), ("小林修了手表。", "我说错了。"),
                       ("小林修了手表。", "换个话题。"), ("小林修了手表。", "撤销。"),
                       ("小林修了手表。", "嗯。", "嗯。", "嗯。", "嗯。")]:
            with self.subTest(prefix=prefix):
                out = decode(dialogue(*prefix, "他把它修好了。"))
                self.assertEqual(out["events"][-1]["predicate"][0], len(prefix))
                self.assertFalse(any(a["span"][0] < len(prefix) for a in out["argument_candidates"]
                                     if a["predicate"][0] == len(prefix)))
