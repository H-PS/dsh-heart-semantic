"""Regression cases for lexical cuts that can manufacture entire frames."""
from unittest import TestCase

from s90_lanes.predicate import decode_boundary
from s90_lanes.predicate.boundary import propose, propose_boundary


class BoundResultTests(TestCase):
    def test_only_the_embedded_result_loses_its_independent_reading(self):
        for text, verb, kind in (
            ("衣服晒干了。", "晒干", "action"),
            ("风把窗帘吹开了。", "吹开", "action"),
            ("她把毛巾拧干。", "拧干", "action"),
            ("玻璃被砸碎了。", "砸碎", "action"),
            ("大雨淋湿了书包。", "淋湿", "action"),
            ("天气变凉了。", "变凉", "condition"),
            ("他把杯子打破了。", "打破", "action"),
        ):
            with self.subTest(text=text):
                cues = propose_boundary(text)
                start = text.index(verb)
                self.assertIn((start, verb, kind), {(c.start, c.word, c.kind) for c in cues})
                self.assertIn((start, verb[0]), {(c.start, c.word) for c in cues})
                self.assertNotIn((start + 1, verb[1]), {(c.start, c.word) for c in cues})

    def test_no_binding_through_a_boundary_or_into_a_new_word(self):
        for text, word in (
            ("衣服干了。", "干"), ("杯子碎了。", "碎"), ("他拉，开吧。", "开"),
            ("他拉🧵开了。", "开"), ("小吹干了活。", "干"), ("请吹干净。", "吹干净"),
            ("她买干花。", "买"), ("风吹干草。", "干"), ("他推开车门。", "开车"),
            ("我擦了桌子，桌子还湿。", "湿"),
        ):
            with self.subTest(text=text):
                self.assertIn(word, {c.word for c in propose_boundary(text)})

    def test_bound_tail_never_generates_arguments_or_becomes_an_echo(self):
        turns = [dict(speaker="A", text="🌧️我淋湿了。"), dict(speaker="B", text="我也是。")]
        decoded = decode_boundary(turns)
        self.assertEqual([e["lemma"] for e in decoded["events"]], ["淋湿", "淋湿"])
        self.assertEqual(decoded["events"][0]["predicate"], [0, 4, 6])
        for key in ("candidates", "events", "argument_candidates", "triples"):
            self.assertNotIn([0, 5, 6], [row["predicate"] for row in decoded[key]])
        self.assertEqual(decode_boundary(turns[:1])["events"], decoded["events"][:1])

    def test_same_turn_state_and_ablation_are_unchanged(self):
        text = "我把衣服吹干了，地面也干了。"
        self.assertEqual([c.start for c in propose_boundary(text) if c.word == "干"], [text.rindex("干")])
        self.assertEqual([c.start for c in propose(text, interior=True) if c.word == "干"],
                         [text.index("干"), text.rindex("干")])

    def test_bare_result_question_does_not_invent_a_historical_actor(self):
        for text in ("吹干了吗？", "淋湿了没？"):
            result = next(c for c in propose_boundary(text) if c.word == text[:2])
            self.assertEqual(result.kind, "condition")
            self.assertIn("result_state", result.signals)
        explicit = next(c for c in propose_boundary("她晒干了吗？") if c.word == "晒干")
        self.assertEqual(explicit.kind, "action")
        turns = [dict(speaker="A", text="小吴拿来毛巾。"), dict(speaker="B", text="吹干了吗？")]
        result = decode_boundary(turns)
        self.assertIn([1, 0, 2], [e["predicate"] for e in result["events"]])
        self.assertFalse([a for a in result["argument_candidates"]
                          if a["predicate"][0] == 1 and a["role"] == "actor"])


class BoundObjectTests(TestCase):
    def dialogue(self, text):
        return [dict(speaker="A", text=text), dict(speaker="B", text="吹干了吗？")]

    def test_activity_tail_is_local_evidence_only(self):
        from s90_lanes.eval.dataset import surface

        for text, head, tail in (("🧼我洗了澡。", "洗", "澡"), ("我洗了个澡。", "洗", "个澡"),
                                 ("我见了面。", "见", "面"), ("我帮了忙。", "帮", "忙")):
            with self.subTest(text=text):
                turns = self.dialogue(text)
                result = decode_boundary(turns)
                self.assertEqual([e["lemma"] for e in result["events"]], [head, "吹干"])
                self.assertEqual(decode_boundary(turns[:1])["events"], result["events"][:1])
                self.assertTrue(any("separable" in c["evidence"] for c in result["candidates"]))
                for key in ("argument_candidates", "triples"):
                    themes = [(a["predicate"][0], surface(turns, a["span"]))
                              for a in result[key] if a["role"] == "theme"]
                    self.assertEqual(themes, [(0, tail)])

    def test_independently_referential_objects_survive(self):
        from s90_lanes.eval.dataset import surface

        for text, obj in (("我洗了毛巾。", "毛巾"), ("我洗了衣服。", "衣服"), ("我洗了澡巾。", "澡巾"),
                          ("我看了书。", "书"), ("我看了两本书。", "两本书"),
                          ("我洗了澡，又买了香皂。", "香皂")):
            with self.subTest(text=text):
                turns = self.dialogue(text)
                result = decode_boundary(turns)
                for key in ("argument_candidates", "triples"):
                    themes = [surface(turns, a["span"]) for a in result[key]
                              if a["role"] == "theme" and a["predicate"][0] == 1]
                    self.assertEqual(themes, [obj])


class ContextTests(TestCase):
    def test_conventional_activities_need_a_right_boundary(self):
        for text, word in (("🚌她打车回家。", "打车"), ("他打球了。", "打球"),
                           ("打卡。", "打卡"), ("你打车花了多少钱？", "打车"),
                           ("他昨天打工。", "打工")):
            with self.subTest(text=text):
                cues = propose_boundary(text)
                start = text.index(word)
                self.assertEqual([(c.word, c.kind) for c in cues if c.start < start + 2 and c.end > start],
                                 [(word, "motion")])
        for text in ("她打车票。", "她打卡片。", "我打了球。", "我打算打球拍的广告。", "打工人。"):
            with self.subTest(text=text):
                self.assertIn("打", {c.word for c in propose_boundary(text)})
                self.assertFalse(any("light_verb" in c.signals for c in propose_boundary(text)))

    def test_complete_activity_and_following_predicate_can_both_win(self):
        turns = [dict(speaker="A", text="🚕我打车花了多少钱？")]
        decoded = decode_boundary(turns)
        self.assertEqual([e["lemma"] for e in decoded["events"]], ["打车", "花"])
        self.assertIn([0, 3, 5], [c["predicate"] for c in decoded["candidates"]])
        for name in ("candidates", "events", "triples", "argument_candidates"):
            self.assertFalse(any(c["predicate"] == [0, 3, 4] for c in decoded[name]))

    def test_unresolved_pronoun_keeps_both_readings_in_search(self):
        from s90_lanes.eval.worker import project
        from s90_lanes.predicate.boundary_diagnostics import predicate_stages

        # The frozen search can drop one adjacent frame without a local actor.
        # Neither predicate should be missing or pruned before frame selection.
        turns = [dict(speaker="A", text="🚕他打车花了多少钱？")]
        decoded = decode_boundary(turns)
        stages = predicate_stages(turns, project(decoded), propose_boundary)
        self.assertNotIn((0, 3, 4), stages)
        for span in ((0, 3, 5), (0, 5, 6)):
            self.assertIn(stages[span], ("selected", "path_or_frame"))

    def test_instrument_requires_independent_evidence_of_a_physical_action(self):
        for text, marker, verb in (("我用锤子把玻璃敲碎了。", "用", "敲碎"),
                                   ("请拿剪刀剪一下。", "拿", "剪"),
                                   ("拿丝带补一下呗。", "拿", "补"),
                                   ("我拿专用工具修一下。", "拿", "修")):
            with self.subTest(text=text):
                start, end = text.index(marker), text.rindex(verb)
                cues = propose_boundary(text)
                self.assertFalse([c for c in cues if start <= c.start < end])
                self.assertIn((end, verb, "action"), {(c.start, c.word, c.kind) for c in cues})
        for text, verb in (("她用了一把伞。", "用"), ("工具我还要用。", "用"),
                           ("我拿走了剪刀。", "拿走"), ("她拿到布料补一下。", "拿到"),
                           ("她拿胶带修补一下。", "修补"),
                           ("她拿好工具修一下。", "拿好"), ("我用完工具剪一下。", "用完"),
                           ("我拿图纸看一下。", "拿"), ("我拿了锤子把窗户敲碎了。", "拿"),
                           ("先拿，剪一下。", "拿"), ("他拿🧵补一下。", "拿")):
            with self.subTest(text=text):
                self.assertIn(verb, {c.word for c in propose_boundary(text)})

    def test_modifiers_cannot_project_inner_actions_or_states(self):
        for text, bad, good in (("这汤有点咸。", "点", "咸"), ("我有点儿累。", "点", "累"),
                                ("你帮忙取一下。", "忙", "取"), ("请帮忙修理机器。", "忙", "修理")):
            with self.subTest(text=text):
                words = {c.word for c in propose_boundary(text)}
                self.assertNotIn(bad, words)
                self.assertIn(good, words)
        for text, verb in (("我没有点菜。", "点"), ("我有点菜的经验。", "点"),
                           ("她忙了。", "忙"), ("请帮忙。", "帮忙"), ("帮了个忙。", "帮了个忙")):
            self.assertIn(verb, {c.word for c in propose_boundary(text)})


class LocationTests(TestCase):
    def test_destination_or_marked_site_cannot_supply_an_inner_event(self):
        for text, place, verb in (
            ("🧊你给冷藏柜除霜了没？", "冷藏柜", "除霜"),
            ("你给冷冻室清灰了吗？", "冷冻室", "清灰"),
            ("我今晚不去排练厅了。", "排练厅", "去"),
            ("她刚到演唱厅。", "演唱厅", "到"),
            ("快递送到冷库。", "冷库", "送到"),
        ):
            with self.subTest(text=text):
                start = text.index(place)
                cues = propose_boundary(text)
                self.assertFalse([c for c in cues if start <= c.start and c.end <= start + len(place)])
                self.assertIn(verb, {c.word for c in cues})

    def test_case_word_needs_a_complete_location_and_cannot_consume_an_action(self):
        for text, verb in (
            ("我去买冰柜。", "买"), ("她去修冷柜。", "修"), ("他到达车站。", "到达"),
            ("她去取寄存柜里的书。", "取"), ("我不去练了。", "练"),
            ("今天很冷，库房没开。", "冷"), ("这间屋子冷了。", "冷"),
            ("我给她练习了吗？", "练习"), ("她把书藏柜子里了。", "藏"),
            ("我去看演唱会。", "看"), ("你给我买冰柜了吗？", "买"),
        ):
            with self.subTest(text=text):
                self.assertIn(verb, {c.word for c in propose_boundary(text)})
