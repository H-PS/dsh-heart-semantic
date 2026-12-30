"""End-to-end checks for response bindings, with the composed route as control."""
import unittest

from s90_lanes.eval.worker import check_projection, project

from .evidence import decode_aligned, decode_alignment_pool, decode_composed, decode_local
from .test_evidence import dialogue


def roles(event):
    return {a["role"]: a["span"] for a in event["arguments"]}


class CalendarComplementTests(unittest.TestCase):
    def test_date_after_a_case_marker_supplies_time_not_place(self):
        for text, predicate, expected in [
                ("🎈我把会议改到周日。", "改", dict(actor=[0, 2, 3], theme=[0, 4, 6], time=[0, 8, 10])),
                ("我约在明天上午。", "约", dict(actor=[0, 0, 1], time=[0, 3, 7])),
                ("小李等到六点。", "等", dict(actor=[0, 0, 2], time=[0, 4, 6])),
                ("推迟到下个月。", "推迟", dict(time=[0, 3, 6])),
                ("我把周三改到周六。", "改", dict(actor=[0, 0, 1], theme=[0, 2, 4], time=[0, 6, 8]))]:
            with self.subTest(text=text):
                turns = dialogue(text)
                out = decode_aligned(turns)
                check_projection(project(out))
                event, = out["events"]
                self.assertEqual(event["lemma"], predicate)
                self.assertEqual(roles(event), expected)
                self.assertEqual(project(out)["candidates"], project(decode_local(turns))["candidates"])
                pool = [a for a in out["argument_candidates"]
                        if a["predicate"] == event["predicate"] and a["span"] == expected["time"]]
                self.assertTrue({"time", "location"} <= {a["role"] for a in pool})

    def test_whole_complement_and_marker_control_the_role(self):
        for text, expected in [
                ("我约在明天书店。", dict(actor=[0, 0, 1], location=[0, 3, 7])),
                ("我把周三改成周六。", dict(actor=[0, 0, 1], theme=[0, 2, 4], result=[0, 6, 8])),
                ("小李等到车站。", dict(actor=[0, 0, 2], location=[0, 4, 6]))]:
            with self.subTest(text=text):
                event, = decode_aligned(dialogue(text))["events"]
                self.assertEqual(roles(event), expected)


class ServiceStateTests(unittest.TestCase):
    def test_locative_modifier_is_separate_from_the_device_under_repair(self):
        for site, device, state in [("客厅", "空调", "漏水"), ("会议室", "灯", "坏"),
                                    ("店里", "空调", "漏水"), ("厨房", "水管", "漏水")]:
            with self.subTest(site=site):
                turns = dialogue(f"🎈{site}的{device}又{state}了？", "师傅刚来修过。")
                out = decode_aligned(turns)
                check_projection(project(out))
                condition, repair = out["events"]
                self.assertEqual(condition["lemma"], state)
                self.assertEqual(repair["lemma"], "修")
                end = 2 + len(site)
                theme = [0, end + 1, end + 1 + len(device)]
                self.assertEqual(roles(condition), dict(location=[0, 2, end], theme=theme))
                self.assertEqual(roles(repair), dict(actor=[1, 0, 2], time=[1, 2, 3], theme=theme))
                item, = [a for a in repair["arguments"] if a["role"] == "theme"]
                self.assertEqual(item["antecedent"]["span"], theme)
                self.assertEqual(item["antecedent"]["predicate"], condition["predicate"])
                self.assertFalse(repair["memory_eligible"])
                self.assertEqual(project(out)["candidates"], project(decode_local(turns))["candidates"])

    def test_ordinary_possessors_and_real_coordination_stay_intact(self):
        for text in ("绿萝的叶子坏了。", "小李的电脑坏了。"):
            with self.subTest(text=text):
                event, = decode_aligned(dialogue(text))["events"]
                self.assertEqual(roles(event), dict(theme=[0, 0, 5]))
        out = decode_aligned(dialogue("小王修了客厅的灯又修了门。"))
        self.assertEqual([e["lemma"] for e in out["events"]], ["修", "修"])
        self.assertEqual([a["span"] for a in out["triples"] if a["role"] == "theme"],
                         [[0, 4, 8], [0, 11, 12]])

    def test_service_change_binds_time_and_place_without_a_separate_patient(self):
        for text, word, expected in [
                ("今天停水。", "停水", dict(time=[0, 0, 2])),
                ("中午停气。", "停气", dict(time=[0, 0, 2])),
                ("🎈小区明天停电。", "停电", dict(location=[0, 2, 4], time=[0, 4, 6])),
                ("宿舍停电了。", "停电", dict(location=[0, 0, 2])),
                ("办公室明天停水。", "停水", dict(location=[0, 0, 3], time=[0, 3, 5])),
                ("我家断网了。", "断网", dict(location=[0, 0, 2]))]:
            with self.subTest(text=text):
                turns = dialogue(text)
                out = decode_aligned(turns)
                event, = out["events"]
                self.assertEqual(event["lemma"], word)
                self.assertEqual(roles(event), expected)
                self.assertEqual(project(out)["candidates"], project(decode_local(turns))["candidates"])
                check_projection(project(out))

    def test_temporal_support_is_inside_the_quote(self):
        turns = dialogue("物业说：“明早停水。”")
        out = decode_aligned(turns)
        announcement, = [e for e in out["events"] if e["quoted"]]
        self.assertEqual(announcement["lemma"], "停水")
        self.assertEqual(roles(announcement), dict(time=[0, 5, 7]))
        self.assertFalse(announcement["memory_eligible"])
        candidate, = [c for c in out["candidates"] if c["predicate"] == announcement["predicate"]]
        self.assertEqual(candidate["stem_predicate"], [0, 7, 8])
        self.assertTrue(any(a["predicate"] == [0, 7, 8] and a["role"] == "theme" and a["span"] == [0, 8, 9]
                            for a in out["argument_candidates"]))

    def test_actor_and_independent_object_are_preserved(self):
        for text in ("小周明天停车。", "小周明天停水泵。", "小周明天停了车。"):
            with self.subTest(text=text):
                event, = decode_aligned(dialogue(text))["events"]
                self.assertEqual(event["lemma"], "停")
                self.assertEqual(roles(event), dict(actor=[0, 0, 2], time=[0, 2, 4],
                                                    theme=[0, 6 if "了" in text else 5, len(text)-1]))


class InstrumentBoundaryTests(unittest.TestCase):
    def test_verbal_measure_ends_the_tool_and_preserves_the_patient(self):
        for texts, word, expected in [
                (("🎈用胶带贴一下吧。",), "贴", dict(instrument=[0, 3, 5])),
                (("拿画笔涂一下呗。",), "涂", dict(instrument=[0, 1, 3])),
                (("用胶带粘一下纸吧。",), "粘", dict(instrument=[0, 1, 3], theme=[0, 6, 7])),
                (("衣服破了。", "拿丝带补一下呗。"), "补", dict(instrument=[1, 1, 3], theme=[0, 0, 2])),
                (("纸盒破了。", "用胶带粘一下吧。"), "粘", dict(instrument=[1, 1, 3], theme=[0, 0, 2]))]:
            with self.subTest(texts=texts):
                turns = dialogue(*texts)
                out = decode_aligned(turns)
                check_projection(project(out))
                event = out["events"][-1]
                self.assertEqual(event["lemma"], word)
                self.assertEqual(roles(event), expected)
                self.assertFalse(event["memory_eligible"])
                if len(turns) > 1:
                    theme, = [a for a in event["arguments"] if a["role"] == "theme"]
                    self.assertEqual(theme["antecedent"]["predicate"], out["events"][0]["predicate"])
                self.assertEqual(project(out)["candidates"], project(decode_local(turns))["candidates"])

    def test_measure_requires_a_verbal_cut_after_a_marked_instrument(self):
        for text in ("拿胶带给我。", "用胶带粘纸吧。", "我想了一下。", "我带了一下孩子。",
                     "用它贴一下吧。", "用水冲一下吧。"):
            with self.subTest(text=text):
                out = decode_aligned(dialogue(text))
                self.assertFalse(any("instrument_cut" in c for c in out["candidates"]))


class MotionPurposeTests(unittest.TestCase):
    def test_activity_and_motion_share_the_subject_without_a_fake_destination(self):
        for text, word, expected in [
                ("🎈去年剧团来公演。", "公演", dict(time=[0, 2, 4], actor=[0, 4, 6])),
                ("小马明天来演讲。", "演讲", dict(actor=[0, 0, 2], time=[0, 2, 4])),
                ("小林来工作。", "工作", dict(actor=[0, 0, 2])),
                ("小林来开会。", "开会", dict(actor=[0, 0, 2])),
                ("小林去游泳。", "游泳", dict(actor=[0, 0, 2])),
                ("我去打车。", "打车", dict(actor=[0, 0, 1])),
                ("我去画画。", "画画", dict(actor=[0, 0, 1])),
                ("小林来买书。", "买", dict(actor=[0, 0, 2], theme=[0, 4, 5])),
                ("我去修电脑。", "修", dict(actor=[0, 0, 1], theme=[0, 3, 5]))]:
            with self.subTest(text=text):
                turns = dialogue(text)
                out = decode_aligned(turns)
                check_projection(project(out))
                event, = out["events"]
                self.assertEqual(event["lemma"], word)
                self.assertEqual(roles(event), expected)
                candidates = {tuple(c["predicate"]): c for c in out["candidates"]}
                head = candidates[tuple(event["predicate"])]
                motion = candidates[tuple(head["purpose_marker"])]
                self.assertGreater(head["joint_confidence"], motion["joint_confidence"])
                self.assertEqual(motion["predicate"][2], event["predicate"][1])
                self.assertEqual(project(out)["candidates"], project(decode_local(turns))["candidates"])

    def test_motion_with_a_place_or_existential_subject_is_preserved(self):
        for text in ("小林来杭州。", "小林去游泳馆。", "小林去开会的地方。", "小林来书店。",
                     "小林来演讲厅。", "小林去会议室开会。", "教室来客人了。"):
            with self.subTest(text=text):
                out = decode_aligned(dialogue(text))
                self.assertFalse(any("purpose_marker" in c for c in out["candidates"]))
        for place in ("开封", "杭州", "洗衣店", "游泳馆"):
            with self.subTest(place=place):
                event, = decode_aligned(dialogue(f"小林来{place}。"))["events"]
                self.assertEqual(event["lemma"], "来")
                self.assertEqual(roles(event), dict(actor=[0, 0, 2], location=[0, 3, 3 + len(place)]))

    def test_nonfactual_activity_retains_its_scope(self):
        for text, word, flag in [("小李没来演讲。", "演讲", "negated"),
                                 ("如果小李去开会。", "开会", "hypothetical")]:
            with self.subTest(text=text):
                event, = decode_aligned(dialogue(text))["events"]
                self.assertEqual(event["lemma"], word)
                self.assertTrue(event[flag])
                self.assertFalse(event["memory_eligible"])


class AttendanceTests(unittest.TestCase):
    def test_answer_takes_the_activity_itself_as_its_object(self):
        for first, reply, expected in [
                ("🎈去年剧团来公演。", "我因为加班没赶上。",
                 dict(actor=[2, 0, 1], cause=[2, 3, 5], theme=[0, 7, 9])),
                ("小王来演讲。", "我没参加。", dict(actor=[2, 0, 1], theme=[0, 3, 5])),
                ("小周来开会。", "我参加过。", dict(actor=[2, 0, 1], theme=[0, 3, 5])),
                ("小林来开会。", "我错过了。", dict(actor=[2, 0, 1], theme=[0, 3, 5]))]:
            with self.subTest(first=first):
                turns = dialogue(first, "你去了吗？", reply)
                base = decode_composed(turns)
                self.assertNotIn("theme", roles(base["events"][-1]))
                out = decode_aligned(turns)
                check_projection(project(out))
                activity, question, answer = out["events"]
                self.assertEqual(roles(answer), expected)
                self.assertEqual(answer["negated"], "没" in reply)
                self.assertFalse(answer["memory_eligible"])
                self.assertTrue(answer["unresolved"])
                theme, = [a for a in answer["arguments"] if a["role"] == "theme"]
                source = theme["antecedent"]
                self.assertEqual(source["kind"], "event")
                self.assertNotIn("role", source)
                self.assertEqual(source["predicate"], activity["predicate"])
                self.assertEqual(source["confidence"], activity["confidence"])
                self.assertEqual(theme["span"], activity["predicate"])
                selected, = [c for c in out["candidates"] if c["predicate"] == answer["predicate"]]
                link = selected["alignment"]
                self.assertTrue(link["selected"])
                anchor, = link["anchors"]
                self.assertEqual(anchor["kind"], "event")
                self.assertEqual(anchor["predicate"], activity["predicate"])
                self.assertEqual(anchor["question"], question["predicate"])
                self.assertEqual(project(out)["argument_candidates"],
                                 project(decode_alignment_pool(turns))["argument_candidates"])

    def test_no_inference_without_a_matching_source_question_and_gap(self):
        first, question, answer = "小王来演讲。", "你去了吗？", "我没赶上。"
        for texts in [("小王没来演讲。", question, answer), ("小王来书店。", question, answer),
                      ("小王来演讲，我去看病。", question, answer),
                      ("小王明天来演讲。", question, answer),
                      ("小王来修电脑。", question, answer), ("小王来睡觉。", question, answer),
                      ("小王说：“小林来演讲。”", question, answer),
                      (first, "你去学校了吗？", answer), (first, "你来做什么？", answer),
                      (first, "他去了吗？", answer), (first, question, "我没赶上火车。"),
                      (first, question, "我没赶上吗？"), (first, question, "小赵没参加。"),
                      (first, question, "我没买。"), (first, question, "嗯。", answer),
                      (first, question, "他说我没参加。")]:
            with self.subTest(texts=texts):
                out = decode_aligned(dialogue(*texts))
                self.assertFalse(any(c.get("alignment", {}).get("relation") == "attendance"
                                     for c in out["candidates"]))
        for speaker in ("B", "C"):
            turns = dialogue(first, question, answer)
            turns[2]["speaker"] = speaker
            out = decode_aligned(turns)
            self.assertNotIn("theme", roles(out["events"][-1]))

    def test_two_events_compete_without_turning_the_question_into_a_source(self):
        out = decode_aligned(dialogue("小王来演讲，小兰来开会。", "你去了吗？", "我没参加。"))
        first, second, question, answer = out["events"]
        self.assertEqual(roles(answer), dict(actor=[2, 0, 1]))
        self.assertFalse(answer["memory_eligible"])
        candidate, = [c for c in out["candidates"] if c["predicate"] == answer["predicate"]]
        self.assertTrue(candidate["ambiguous_source"])
        self.assertFalse(candidate["alignment"]["selected"])
        self.assertEqual([a["span"] for a in out["argument_candidates"] if a["predicate"] == answer["predicate"]
                          and a["role"] == "theme"], [first["predicate"], second["predicate"]])


class ParallelMotionTests(unittest.TestCase):
    def test_additive_motion_recovers_only_the_destination(self):
        for first, reply, place, local in [
                ("小白去商场了。", "你也去吗？", [0, 3, 5], dict(actor=[1, 0, 1])),
                ("中午去市场。", "我也去。", [0, 3, 5], dict(actor=[1, 0, 1])),
                ("🎈小林去了书店。", "我明天也去。", [0, 6, 8], dict(actor=[1, 0, 1], time=[1, 1, 3]))]:
            with self.subTest(reply=reply):
                turns = dialogue(first, reply)
                control = decode_composed(turns)
                self.assertEqual(roles(control["events"][-1]), local)
                out = decode_aligned(turns)
                check_projection(project(out))
                source, event = out["events"]
                self.assertEqual(roles(event), dict(local, location=place))
                self.assertFalse(event["memory_eligible"])
                inherited, = [a for a in event["arguments"] if "antecedent" in a]
                self.assertEqual(inherited["antecedent"]["span"], place)
                self.assertEqual(inherited["antecedent"]["predicate"], source["predicate"])
                self.assertEqual(inherited["antecedent"]["confidence"], source["confidence"])
                candidate, = [c for c in out["candidates"] if c["predicate"] == event["predicate"]]
                self.assertTrue(candidate["alignment"]["selected"])
                self.assertEqual(candidate["alignment"]["roles"], roles(event))
                pool = decode_alignment_pool(turns)
                self.assertEqual(project(pool)["argument_candidates"], project(out)["argument_candidates"])

    def test_two_destinations_stay_visible_without_an_arbitrary_choice(self):
        for second in ("车站", "杭州"):
            with self.subTest(second=second):
                out = decode_aligned(dialogue(f"小林去书店，又去{second}。", "我也去。"))
                self.assert_ambiguous(out)

    def assert_ambiguous(self, out):
        event = out["events"][-1]
        self.assertEqual(roles(event), dict(actor=[1, 0, 1]))
        self.assertFalse(event["memory_eligible"])
        candidate, = [c for c in out["candidates"] if c["predicate"] == event["predicate"]]
        self.assertTrue(candidate["ambiguous_source"])
        self.assertFalse(candidate["alignment"]["selected"])
        self.assertEqual([a["span"] for a in out["argument_candidates"]
                          if a["predicate"] == event["predicate"] and a["role"] == "location"],
                         [[0, 3, 5], [0, 8, 10]])

    def test_motion_must_echo_a_place_across_one_turn(self):
        for texts in [("小林去书店。", "我也去学校。"), ("小林去书店。", "我也去看书。"),
                      ("小林去书店。", "我去。"), ("小林去书店。", "我也回。"),
                      ("小林去看书。", "我也去。"), ("小林没去书店。", "我也去。"),
                      ("小林去书店。", "如果我也去。"), ("小林去书店。", "他说我也去。"),
                      ("小林去书店。", "嗯。", "我也去。"), ("如果小林去书店。", "我也去。")]:
            with self.subTest(texts=texts):
                out = decode_aligned(dialogue(*texts))
                self.assertFalse(any("alignment" in c for c in out["candidates"]))
                self.assertFalse(any(a["role"] == "location" and a["span"][0] < a["predicate"][0]
                                     for a in out["triples"]))


class MarkedPronounTests(unittest.TestCase):
    def test_object_becomes_instrument_without_displacing_the_new_patient(self):
        turns = dialogue("🎈小刚带了摄像机。", "他用它录了视频。")
        control = decode_composed(turns)
        self.assertNotIn("instrument", roles(control["events"][-1]))
        out = decode_aligned(turns)
        check_projection(project(out))
        first, reply = out["events"]
        self.assertEqual(roles(first), dict(actor=[0, 2, 4], theme=[0, 6, 9]))
        self.assertEqual(roles(reply), dict(actor=[0, 2, 4], instrument=[0, 6, 9], theme=[1, 5, 7]))
        self.assertFalse(reply["memory_eligible"])
        for item in reply["arguments"]:
            if item["role"] == "theme":
                self.assertNotIn("antecedent", item)
                continue
            origin = item["antecedent"]
            self.assertEqual(origin["predicate"], first["predicate"])
            self.assertEqual(origin["role"], "actor" if item["role"] == "actor" else "theme")
            self.assertEqual(origin["span"], item["span"])
            self.assertEqual(origin["confidence"], first["confidence"])
        pool = decode_alignment_pool(turns)
        self.assertEqual(project(pool)["argument_candidates"], project(out)["argument_candidates"])
        self.assertEqual([c["predicate"] for c in control["candidates"]],
                         [c["predicate"] for c in out["candidates"]])

    def test_local_actor_stays_local(self):
        for marker in ("用", "拿"):
            with self.subTest(marker=marker):
                out = decode_aligned(dialogue("小林拿了剪刀。", f"我{marker}它剪了纸。"))
                reply = out["events"][-1]
                self.assertEqual(roles(reply), dict(actor=[1, 0, 1], instrument=[0, 4, 6], theme=[1, 5, 6]))
                self.assertFalse(reply["memory_eligible"])

    def test_person_in_the_object_slot_can_be_a_recipient(self):
        turns = dialogue("你见过导游吗？", "我给她打了电话。")
        out = decode_aligned(turns)
        question, reply = out["events"]
        self.assertEqual(roles(reply), dict(actor=[1, 0, 1], recipient=[0, 3, 5], theme=[1, 5, 7]))
        item, = [a for a in reply["arguments"] if a["role"] == "recipient"]
        self.assertEqual(item["antecedent"]["role"], "theme")
        self.assertEqual(item["antecedent"]["predicate"], question["predicate"])
        self.assertFalse(reply["memory_eligible"])

    def test_tool_excludes_the_purpose_question_and_keeps_a_measured_object(self):
        for phrase in ("干嘛", "做什么", "干什么", "干吗"):
            with self.subTest(phrase=phrase):
                out = decode_aligned(dialogue(f"你用勺子{phrase}？", "我用它舀了点汤。"))
                source, reply = out["events"]
                self.assertEqual(roles(reply), dict(actor=[1, 0, 1], instrument=[0, 2, 4], theme=[1, 5, 7]))
                tool, = [a for a in reply["arguments"] if a["role"] == "instrument"]
                anchor = tool["antecedent"]
                self.assertEqual(roles(source)[anchor["role"]], tool["span"])
                self.assertEqual(anchor["predicate"], source["predicate"])

    def test_marked_tool_beats_the_prior_patient_and_never_relays(self):
        turns = dialogue("小林用剪刀裁了纸。", "他又用它剪了布。", "我用它剪了线。")
        first, second, last = decode_aligned(turns)["events"]
        self.assertEqual(roles(second), dict(actor=[0, 0, 2], instrument=[0, 3, 5], theme=[1, 6, 7]))
        tool, = [a for a in second["arguments"] if a["role"] == "instrument"]
        self.assertEqual(tool["antecedent"]["predicate"], first["predicate"])
        self.assertEqual(tool["antecedent"]["role"], "instrument")
        self.assertFalse(any(a["role"] == "instrument" and "antecedent" in a for a in last["arguments"]))

    def test_two_people_compete_for_recipient_instead_of_preferring_the_agent(self):
        turns = dialogue("小林见了导游。", "我给她打了电话。")
        self.assertEqual(roles(decode_composed(turns)["events"][-1])["recipient"], [0, 0, 2])
        out = decode_aligned(turns)
        reply = out["events"][-1]
        self.assertEqual(roles(reply), dict(actor=[1, 0, 1], recipient=[1, 2, 3], theme=[1, 5, 7]))
        self.assertFalse(reply["memory_eligible"])
        candidate, = [c for c in out["candidates"] if c["predicate"] == reply["predicate"]]
        self.assertTrue(candidate["ambiguous_source"])
        self.assertEqual({tuple(a["span"]) for a in out["argument_candidates"]
                          if a["predicate"] == reply["predicate"] and a["role"] == "recipient"},
                         {(0, 0, 2), (0, 4, 6), (1, 2, 3)})

    def test_case_link_requires_an_explicit_compatible_single_referent(self):
        for texts in [("小林拿了剪刀。", "我用刀剪了纸。"), ("小林拿了剪刀。", "我用它剪了它。"),
                      ("小林拿了剪刀和尺子。", "我用它剪了纸。"), ("我见了导游。", "我用它剪了纸。"),
                      ("小林没拿剪刀。", "我用它剪了纸。"), ("你拿了剪刀。", "他说我用它剪了纸。"),
                      ("小林拿了剪刀。", "换个话题。", "我用它剪了纸。"),
                      ("你见过相机吗？", "我给她打了电话。")]:
            with self.subTest(texts=texts):
                out = decode_aligned(dialogue(*texts))
                self.assertFalse(any("alignment" in c for c in out["candidates"]))


class NominalTopicTests(unittest.TestCase):
    def test_a_topic_question_needs_no_invented_source_predicate(self):
        for question, answer, expected in [
                ("那块瓷砖呢？", "它被工人敲成了两半。",
                 dict(actor=[1, 2, 4], theme=[0, 0, 4], result=[1, 7, 9])),
                ("那件大衣呢？", "我早就洗了。", dict(actor=[1, 0, 1], theme=[0, 0, 4])),
                ("🎈那本书呢？", "我看过了。", dict(actor=[1, 0, 1], theme=[0, 2, 5])),
                ("那把剪刀呢？", "我把它收好了。", dict(actor=[1, 0, 1], theme=[0, 0, 4]))]:
            with self.subTest(question=question):
                turns = dialogue(question, answer)
                base = decode_composed(turns)
                out = decode_aligned(turns)
                check_projection(project(out))
                self.assertEqual(project(base)["candidates"], project(out)["candidates"])
                self.assertFalse(any(a["span"][0] == 0 for a in base["triples"]))
                event, = out["events"]
                self.assertEqual(event["predicate"][0], 1)
                self.assertEqual(roles(event), expected)
                self.assertTrue(event["unresolved"])
                self.assertFalse(event["memory_eligible"])
                theme, = [a for a in event["arguments"] if a["role"] == "theme"]
                self.assertIn("frame:history-topic", theme["evidence"])
                self.assertNotIn("antecedent", theme)
                selected, = [c for c in out["candidates"] if c["predicate"] == event["predicate"]]
                self.assertTrue(selected["alignment"]["selected"])
                anchor, = selected["alignment"]["anchors"]
                self.assertNotIn("predicate", anchor)
                self.assertEqual(anchor["span"], theme["span"])
                self.assertEqual(anchor["provenance"], event["provenance"])
                self.assertTrue(any(a["predicate"] == event["predicate"] and a["role"] == "theme"
                                    and a["span"] == theme["span"] for a in out["argument_candidates"]))

    def test_nominal_focus_is_not_a_general_history_anchor(self):
        for texts in [("那件毛衣呢？", "我洗了床单。"), ("那件毛衣呢？", "我上班了。"),
                      ("那件毛衣呢？", "我睡了。"), ("那件毛衣呢？", "我把它送给他了吗？"),
                      ("那件大衣和外套呢？", "我洗了。"), ("那位老师呢？", "我看了。"),
                      ("那件大衣。", "我洗了。"), ("那件大衣呢？", "嗯。", "我洗了。"),
                      ("那件毛衣呢？", "他说我洗了。"), ("那件毛衣呢？", "如果我洗了。")]:
            with self.subTest(texts=texts):
                out = decode_aligned(dialogue(*texts))
                self.assertFalse(any("frame:history-topic" in a["evidence"]
                                     for a in out["argument_candidates"]))
        turns = dialogue("那本书呢？", "我看了。", "我也看了。")
        out = decode_aligned(turns)
        self.assertFalse(any(a["span"][0] == 0 and a["predicate"][0] == 2
                             for a in out["argument_candidates"]))
