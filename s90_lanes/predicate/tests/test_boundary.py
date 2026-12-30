"""Contract tests for the opt-in boundary proposer."""
from collections import Counter
from copy import deepcopy
from functools import partial
from unittest import TestCase
from unittest.mock import patch

from baselines.s89_b import lattice
from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result
from s90_lanes.eval.worker import check_projection, project, resolve
from s90_lanes.predicate.boundary import propose
from s90_lanes.predicate.boundary_predictor import _decode


class BoundaryTests(TestCase):
    def test_open_compounds_and_overlaps(self):
        text = "我拧不紧，你试试，还是松垮垮的。"
        cues = propose(text)
        self.assertTrue({"拧", "拧不紧", "试试", "松垮垮"} <= {cue.word for cue in cues})
        self.assertEqual(len(cues), len({(cue.start, cue.end) for cue in cues}))
        for cue in cues:
            self.assertEqual(cue.word, text[cue.start:cue.end])

    def test_shared_context_and_repeated_surfaces(self):
        text = "请锉一下，再锉一遍。"
        self.assertEqual([cue.start for cue in propose(text) if cue.word == "锉"], [1, 6])

    def test_fences_and_lexical_kind(self):
        text = "小江昨晚喜欢看书。"
        cues = propose(text)
        self.assertTrue(all(cue.start >= 4 and cue.end <= 8 for cue in cues))
        self.assertIn(("喜欢", "mental"), {(cue.word, cue.kind) for cue in cues})
        self.assertFalse(propose("嗯，啊？🧺"))

    def test_two_labels_for_one_right_edge_do_not_boost_the_prior(self):
        text = "木匠锉了木料。"
        cue = next(c for c in propose(text) if c.word == "匠锉")
        self.assertEqual(cue.signals, ("aspect",))
        self.assertLess(lattice.prior(text, cue), 0)
        paired = next(c for c in propose("我锉了木料。") if c.word == "锉")
        self.assertEqual(paired.signals, ("argument", "aspect"))

    def test_implicit_kind_requires_history(self):
        self.assertFalse(any("echo" in cue.signals for cue in propose("我也是。")))
        cues = propose("我也是。", {"kind": "mental"})
        self.assertEqual([(cue.word, cue.kind) for cue in cues if "echo" in cue.signals],
                         [("也是", "mental")])

    def test_compact_pool_avoids_word_fragments(self):
        text = "他毕业了，我喜欢旅行。"
        wide = {c.word for c in propose(text, compact=False)}
        kept = {c.word for c in propose(text)}
        self.assertTrue(kept < wide)
        self.assertTrue({"毕业", "喜欢"} <= kept)
        self.assertTrue({"毕", "业", "喜", "欢"}.isdisjoint(kept))

    def test_short_subjects_resultatives_and_adjacent_events(self):
        for text, expected in [("昨天地震了。", "地震"), ("花蔫。", "蔫"),
                               ("她看了呆住了。", "呆住"), ("我跑出去。", "跑出去")]:
            with self.subTest(text=text):
                self.assertIn(expected, {c.word for c in propose(text)})

    def test_report_markers_are_atomic_but_verbs_remain_available(self):
        for prefix in ("听说", "听人说", "据称"):
            cues = propose(prefix + "他们搬家了。")
            self.assertTrue(cues)
            self.assertTrue(all(c.start >= len(prefix) for c in cues))
        self.assertIn("听", {c.word for c in propose("你听音乐吗？")})

    def test_lexical_run_edges_are_distinct_from_inner_cuts(self):
        cues = propose("买花，我买菜。")
        first, second = [cue for cue in cues if cue.word == "买"]
        self.assertEqual(set(first.signals), {"head", "lex"})
        self.assertEqual(set(second.signals), {"argument", "lex"})
        last = next(c for c in propose("随便看。") if c.word == "看")
        self.assertEqual(set(last.signals), {"tail", "lex"})

    def test_nested_and_aspect_ambiguous_complements(self):
        for word in ("搬过来", "跳过去", "走不进去", "拿得回来", "讲不清楚", "睡不着"):
            with self.subTest(word=word):
                self.assertIn(word, {c.word for c in propose("我" + word + "。")})

    def test_internal_stem_and_result_are_alternatives(self):
        for text, stem, whole in [
            ("她把茶壶擦干净了。", "擦", "擦干净"),
            ("风把纸窗刮破了。", "刮", "刮破"),
            ("新零件卡住转轴。", "卡", "卡住"),
        ]:
            with self.subTest(text=text):
                old = {(c.start, c.end): c for c in propose(text)}
                cues = propose(text, interior=True)
                new = {(c.start, c.end): c for c in cues}
                self.assertEqual(len(new), len(cues))
                self.assertLess(old.items(), new.items())
                self.assertTrue({stem, whole} <= {c.word for c in cues})

    def test_interior_edges_respect_protected_regions_and_word_interiors(self):
        text = "小满，昨晚我把锅洗干净了，后来又毕业了。"
        cues = propose(text, interior=True)
        self.assertTrue(all(c.start >= 5 for c in cues))
        self.assertFalse({"毕", "业", "小满", "昨晚"} & {c.word for c in cues})
        for text in ("墙，碎了。", "墙😀碎了。", "我不在。", "我把。", "昨天已经在家。", "我如果在家。"):
            self.assertEqual(propose(text, interior=True), propose(text))

    def test_interior_locations_and_aspect_ambiguity(self):
        text = "旧铁皮铆在桥上，我没走过这条路。"
        words = {c.word for c in propose(text, interior=True)}
        self.assertTrue({"铆", "走", "走过"} <= words)

    def test_interior_keeps_the_whole_stem_before_a_suffix(self):
        for phrase in ("整理坏", "整理过", "观察过", "整理干净"):
            with self.subTest(phrase=phrase):
                words = {c.word for c in propose("他" + phrase + "。", interior=True)}
                self.assertIn(phrase, words)
                self.assertNotIn(phrase[1:], words)
        self.assertFalse(any("experiential" in c.signals for c in propose("看过来。", interior=True)))

    def test_interior_keeps_multi_character_stems_across_complement_boundaries(self):
        for phrase, signal in [
            ("记录下来", "direction"), ("保存起来", "direction"),
            ("整理不好", "potential"), ("打印不出来", "potential"),
            ("打扫得干净", "potential"),
        ]:
            with self.subTest(phrase=phrase):
                prefix = "🧾小齐把文件"
                text = prefix + phrase + "。"
                spans = [(c.start, c.word) for c in propose(text, interior=True)
                         if signal in c.signals]
                self.assertEqual(spans, [(len(prefix), phrase)])
                self.assertIn(phrase[1:], {c.word for c in propose(text)})

    def test_interior_distinguishes_motion_stems_from_function_words_before_guo(self):
        for stem in ("来", "去"):
            text = "他没" + stem + "过。"
            self.assertIn(stem + "过", {c.word for c in propose(text, interior=True)})
        for text in ("我把过。", "她也过。", "我去过来。", "他来，过了。"):
            self.assertFalse(any("experiential" in c.signals for c in propose(text, interior=True)))

    def test_turn_budget_and_order(self):
        text = "我喜欢看书，再去买花。" * 100
        cues = propose(text)
        self.assertEqual(len(cues), 40)
        self.assertEqual(cues, sorted(cues, key=lambda cue: (cue.end, cue.start)))
        self.assertEqual(cues, propose(text))

    def test_repeated_words_do_not_starve_new_evidence_at_the_budget(self):
        prefix = "她买花，" * 90
        text = prefix + "小吴刚刚修车，还拧不紧。我也是。"
        cues = propose(text, {"kind": "action"}, interior=True)
        self.assertEqual(len(cues), 40)
        self.assertEqual(len({(c.start, c.end) for c in cues}), 40)
        self.assertTrue({"修", "拧不紧", "也是"} <= {c.word for c in cues if c.start >= len(prefix)})
        self.assertGreater(sum(c.word == "买" for c in cues), 1)
        self.assertFalse(any(c.word == "花" for c in cues))

    def test_unanchored_fragments_do_not_displace_repeated_lexical_edges(self):
        text = "我买花。" * 50 + "蓝灰白紫。"
        cues = propose(text)
        self.assertEqual([c.word for c in cues], ["买"] * 40)

    def test_a_two_sided_open_edge_survives_the_same_budget_in_both_arms(self):
        prefix = "小丁昨天搬家，" * 50
        for compact in (True, False):
            cues = propose(prefix + "我锉了木料。", compact=compact)
            self.assertEqual(len(cues), 40)
            late = [c for c in cues if c.start == len(prefix) + 1]
            self.assertEqual([(c.word, c.signals) for c in late], [("锉", ("argument", "aspect"))])


class IntegratedBoundaryTests(TestCase):
    def words(self, text):
        from s90_lanes.predicate.boundary import propose_boundary

        cues = propose_boundary(text)
        self.assertEqual(len(cues), len({(c.start, c.end) for c in cues}))
        self.assertTrue(all(text[c.start:c.end] == c.word for c in cues))
        return {c.word for c in cues}

    def test_seed_words_can_cross_modal_cuts_without_fabricating_a_complement(self):
        words = self.words("我觉得需要先想一想，再把地图贴到墙上。")
        self.assertTrue({"觉得", "需要", "想", "贴到"} <= words)
        self.assertTrue({"觉", "觉得需", "需", "一"}.isdisjoint(words))
        self.assertNotIn("记得这", self.words("我记得这个地方。"))
        self.assertIn("记得住", self.words("门牌号记得住吗？"))

    def test_compounds_inside_long_clauses_and_protected_seeds(self):
        words = self.words("🧺请按下开关并推开木门，收集材料再记录下来。")
        self.assertTrue({"按下", "推开", "收集", "记录下来"} <= words)
        for text, blocked in [("小推开车。", "推开"), ("我需，要求。", "需要"),
                              ("请把书买过来。", "买过"), ("她收🧵集。", "收集")]:
            with self.subTest(text=text):
                self.assertNotIn(blocked, self.words(text))

    def test_generic_particle_edges_do_not_crowd_out_open_stems(self):
        words = self.words("它，三个，一箱，这件，昨天我锉了木料。")
        self.assertIn("锉", words)
        self.assertTrue({"它", "三", "三个", "一", "一箱", "这", "这件"}.isdisjoint(words))
        self.assertTrue({"没有", "不是", "给", "走不出去"} <= self.words("没有，不是，我给你，走不出去。"))

    def test_multichar_modifiers_supply_new_open_starts_without_fragmenting(self):
        from s90_lanes.predicate.boundary import propose_boundary

        for text, marker, verb in [
            ("🧵他随后校准参数。", "随后", "校准"),
            ("工人按时清点工具。", "按时", "清点"),
            ("司机立刻绕行山路。", "立刻", "绕行"),
            ("她慢慢翻阅相册。", "慢慢", "翻阅"),
        ]:
            with self.subTest(text=text):
                start = text.index(marker)
                end = start + len(marker)
                cues = propose_boundary(text)
                self.assertIn((end, verb), {(cue.start, cue.word) for cue in cues})
                self.assertTrue(all(cue.end <= start or cue.start >= end for cue in cues))

    def test_modifiers_do_not_create_new_noun_suffixes_or_shorten_two_sided_verbs(self):
        words = self.words("投影仪立刻失灵了。")
        self.assertIn("失灵", words)
        self.assertTrue({"仪", "影仪", "失"}.isdisjoint(words))
        words = self.words("列车因为大雾晚点了。")
        self.assertIn("晚点", words)
        self.assertTrue({"大", "大雾"}.isdisjoint(words))
        self.assertIn("买", self.words("昨天我随后买花。"))
        self.assertIn("锉", self.words("工人立刻锉了木料。"))

    def test_modifier_does_not_split_time_names_or_a_lexical_overlap(self):
        for text, keep in [("她一起床就出门。", "起床"), ("他周一起床很早。", "起床"),
                           ("我没有收到信。", "没有"), ("她跑得很快。", "快"),
                           ("她明明可以。", "可以")]:
            with self.subTest(text=text):
                self.assertIn(keep, self.words(text))
        self.assertNotIn("老", self.words("老李随后骑车出门。"))

    def test_temporal_modifier_cannot_emit_an_embedded_action(self):
        for text, bad, good in [
            ("他后来又出发了。", "来", "出发"),
            ("晚点再打电话。", "点", "打电话"),
            ("早点儿就去跑步。", "点", "跑步"),
        ]:
            with self.subTest(text=text):
                self.assertNotIn(bad, self.words(text))
                self.assertIn(good, self.words(text))
        for text, word in [("她昨晚点了面。", "点"), ("请以后来这里。", "来"),
                           ("后来我来了。", "来"), ("没有。", "没有")]:
            self.assertIn(word, self.words(text))

    def test_delay_predication_and_polite_request_are_kept_whole(self):
        from s90_lanes.predicate.boundary import propose_boundary

        cues = propose_boundary("🧵航班晚点了。")
        self.assertIn(("晚点", "condition"), {(c.word, c.kind) for c in cues})
        self.assertNotIn("点", {c.word for c in cues})
        self.assertIn("麻烦", self.words("那就麻烦您了。"))
        self.assertTrue({"麻", "烦", "麻烦"}.isdisjoint(self.words("麻烦你先关门。")))
        self.assertIn("烦", self.words("他很烦。"))

    def test_changes_in_age_and_size_are_not_protected_as_nicknames(self):
        for text, stem in [("风声因此小了。", "小"), ("他老了。", "老"),
                           ("🧥外套变小了。", "小")]:
            with self.subTest(text=text):
                self.assertIn(stem, self.words(text))
        self.assertTrue({"小", "老", "小吴", "老陈"}.isdisjoint(self.words("小吴找老陈。")))

    def test_clause_heads_require_an_independent_local_predication(self):
        from s90_lanes.predicate.boundary import propose_boundary

        for text, word in [
            ("🪴我听说小秦刚搬家。", "听说"), ("听说这家茶馆明天不开门。", "听说"),
            ("她没想到他会迟到。", "想到"), ("想到他们昨天搬家了。", "想到"),
            ("听说他毕业了换个话题再谈工作。", "听说"),
        ]:
            with self.subTest(text=text):
                cues = propose_boundary(text)
                self.assertEqual([(c.start, c.word, c.kind) for c in cues if "clause" in c.signals],
                                 [(text.index(word), word, "open")])
                if word == "听说":
                    self.assertTrue({"听", "说"}.isdisjoint(c.word for c in cues))
        for text, word in [
            ("我听说而已。", "听说"), ("听说这本书。", "听说"),
            ("听说读写练习", "听说"), ("小听说他搬家了。", "听说"),
            ("听说她，后来我搬家了。", "听说"), ("听说她换个话题我毕业了。", "听说"),
            ("听说她🧵搬家了。", "听说"), ("我想到北京旅游。", "想到"),
            ("我想到她家吃饭。", "想到"), ("想到那家店买茶。", "想到"),
            ("我想到他的公司上班。", "想到"), ("我想，到他家吃饭。", "想到"),
            ("我想到他那里吃饭。", "想到"), ("我想到他们学校打球。", "想到"),
            ("听说她的照片。", "听说"), ("听说这家的照片。", "听说"),
        ]:
            with self.subTest(text=text):
                self.assertNotIn(word, self.words(text))

    def test_open_clause_head_does_not_claim_the_report_or_change_its_inner_event(self):
        from s90_lanes.predicate import decode_boundary

        turns = [dict(speaker="A", text="🪴我听说她搬家了。")]
        output = decode_boundary(turns)
        heads = [c for c in output["candidates"] if "clause" in c["evidence"]]
        self.assertEqual([c["predicate"] for c in heads], [[0, 3, 5]])
        self.assertIn("fusion:alternative", heads[0]["evidence"])
        self.assertEqual([(e["lemma"], e["source"]) for e in output["events"]],
                         [("搬家", "reported")])

    def test_disposal_constructions_keep_the_stem_and_attached_goal(self):
        for text, stem, full in [
            ("请把材料保存到共享盘。", "保存", "保存到"),
            ("将资料整理进册子里。", "整理", "整理进"),
            ("📝她把留言写在信封上。", "写", "写在"),
            ("把它钉在展板上。", "钉", "钉在"),
            ("他把图纸扫描成了电子稿。", "扫描", "扫描成"),
            ("把小吴调到前台。", "调", "调到"),
            ("将海报收集到文件夹。", "收集", "收集到"),
            ("把字条贴到窗台上。", "贴", "贴到"),
        ]:
            with self.subTest(text=text):
                self.assertTrue({stem, full} <= self.words(text))
        words = self.words("把花插进瓶里，把茶倒进壶里。")
        self.assertTrue({"插", "插进", "倒", "倒进"} <= words)
        self.assertTrue({"花插", "茶倒"}.isdisjoint(words))

    def test_goal_filters_respect_aspect_and_lexical_stem_boundaries(self):
        self.assertIn("射进", self.words("一束光射进了阁楼。"))
        words = self.words("收集起来，讨论不出来。")
        self.assertTrue({"收集起来", "讨论不出来"} <= words)
        self.assertTrue({"集起来", "论不出来"}.isdisjoint(words))

    def test_separable_activities_keep_the_original_aspect_and_lexical_head(self):
        from s90_lanes.predicate.boundary import propose_boundary

        for word in ("请了假", "打过电话", "散了步", "上过课", "洗了澡"):
            with self.subTest(word=word):
                text = "🧵我昨天" + word + "。"
                cues = propose_boundary(text)
                self.assertEqual([(c.start, c.word) for c in cues if "separable" in c.signals],
                                 [(4, word)])
                self.assertNotIn(word[2:], {c.word for c in cues})
                if word[0] in lattice.KINDS:
                    self.assertIn(word[0], {c.word for c in cues})
                self.assertNotIn(word, {c.word for c in propose(text, interior=True)})

    def test_separable_activities_reject_noun_continuations_and_crossings(self):
        for text, blocked in [
            ("他上了班车。", "上了班"), ("我打了电话卡的号码。", "打了电话"),
            ("请了假期工。", "请了假"), ("散了，步子慢些。", "散了步"),
            ("小张请了🧵假。", "请了假"), ("他走了开。", "走了开"),
            ("她拿了走。", "拿了走"), ("请了小假。", "请了假"),
        ]:
            with self.subTest(text=text):
                self.assertNotIn(blocked, self.words(text))

    def test_separable_activity_is_bound_to_negation_and_does_not_force_a_whole_word(self):
        from s90_lanes.predicate import decode_boundary

        turns = [dict(speaker="A", text="🧵我没请过假。"), dict(speaker="B", text="她洗了澡。")]
        output = decode_boundary(turns)
        self.assertEqual([(e["predicate"], e["lemma"]) for e in output["events"]],
                         [([0, 4, 7], "请过假"), ([1, 1, 2], "洗")])
        self.assertEqual(output["events"][0]["status"], "not_asserted")
        self.assertTrue({"散了步", "洗了澡"} <= self.words("刚散了步又洗了澡。"))

    def test_quantifier_and_title_context_does_not_hide_independent_actions(self):
        words = self.words("我找教练接点水，再买点茶。")
        self.assertTrue({"找", "接", "买"} <= words)
        self.assertTrue({"教", "练", "点", "接点", "点水"}.isdisjoint(words))
        for text in ("我点了小菜。", "请帮点外卖。", "我想点茶。", "拿，点一下。"):
            with self.subTest(text=text):
                self.assertIn("点", self.words(text))
        self.assertIn("练", self.words("我练书法。"))
        self.assertIn("教", self.words("我教大家。"))
        self.assertTrue({"教", "练习"} <= self.words("我教练习生画画。"))

    def test_only_supported_compounds_inherit_their_stem_type(self):
        from s90_lanes.predicate.boundary import propose_boundary

        cues = propose_boundary("把木箱藏在柜子里，记录下来，再跑出去。")
        by_word = {c.word: c for c in cues}
        for word, kind in [("藏在", "action"), ("记录下来", "action"), ("跑出去", "motion")]:
            self.assertEqual(by_word[word].kind, kind)
            self.assertIn("stem:" + kind, by_word[word].signals)
            self.assertNotIn("lex", by_word[word].signals)
        for text, word in [("我听不明白。", "听不明白"), ("我看不懂。", "看不懂"),
                           ("我需要纸。", "需要"), ("他把牌子钉在门上。", "钉在")]:
            with self.subTest(text=text):
                match = next(c for c in propose_boundary(text) if c.word == word)
                self.assertEqual(match.kind, "open")

    def test_quantified_objects_support_one_complete_action_before_le(self):
        from s90_lanes.predicate.boundary import propose_boundary

        for text, stem in [("📝店主囤了两箱纸。", "囤"), ("工人舀了三碗汤。", "舀"),
                           ("她分了我一份。", "分"), ("这双鞋花了多少钱？", "花"),
                           ("她采购了两盒粉笔。", "采购")]:
            with self.subTest(text=text):
                cues = propose_boundary(text)
                self.assertEqual([(c.word, c.kind) for c in cues if "frame:quantity" in c.signals],
                                 [(stem, "action")])
                self.assertIn(stem, {c.word for c in propose(text, interior=True)})
                self.assertFalse(any("lex" in c.signals for c in cues if c.word == stem))

    def test_quantity_support_cannot_cross_boundaries_or_split_a_known_stem(self):
        from s90_lanes.predicate.boundary import propose_boundary

        for text in ("我购买了两箱纸。", "我用完了两瓶水。", "我囤，两箱水。",
                     "她等了两天。", "她瘦了多少？", "我睡了三小时。", "囤了，三箱水。"):
            self.assertFalse(any("frame:quantity" in c.signals for c in propose_boundary(text)), text)

    def test_question_after_a_marked_object_supports_the_whole_action(self):
        from s90_lanes.predicate.boundary import propose_boundary

        for text, stem in [("你给风扇清灰了没？", "清灰"), ("把管道疏通了吗？", "疏通")]:
            cues = propose_boundary(text)
            self.assertEqual([(c.word, c.kind) for c in cues if "frame:polar" in c.signals],
                             [(stem, "action")])
        for text in ("你要奶茶了吗？", "你给他钱了没？", "给我，清灰了没？",
                     "你把文件整理了没？", "你把书送到学校了吗？", "你给风扇清灰了没多久。",
                     "给你买咖啡了吗？", "你给她发照片了吗？", "你把书放卧室了吗？",
                     "一把钥匙生锈了吗？"):
            self.assertFalse(any("frame:polar" in c.signals for c in propose_boundary(text)), text)

    def test_opposing_lexical_edges_compete_in_the_same_decode(self):
        from s90_lanes.predicate import decode_boundary

        turns = [dict(speaker="A", text="🧵我先接点水。"),
                 dict(speaker="B", text="我把文件保存到桌面。")]
        result = decode_boundary(turns)
        self.assertEqual([e["lemma"] for e in result["events"]], ["接", "保存到"])
        self.assertEqual(result["events"][0]["predicate"], [0, 4, 5])
        self.assertTrue({(1, 4, 6), (1, 4, 7)} <= {tuple(c["predicate"]) for c in result["candidates"]})

    def test_stem_typing_keeps_scope_and_causal_history(self):
        from s90_lanes.predicate import decode_boundary

        turns = [dict(speaker="A", text="我没把纸条藏在衣柜里。"),
                 dict(speaker="B", text="我听说她把照片发到班里。")]
        result = decode_boundary(turns)
        events = result["events"]
        self.assertEqual([(e["lemma"], e["status"]) for e in events],
                         [("藏在", "not_asserted"), ("发到", "not_asserted")])
        self.assertEqual(events[1]["source"], "reported")
        self.assertEqual(events[:1], decode_boundary(turns[:1])["events"])

    def test_mid_turn_switch_limits_only_old_echoes_and_replays_exactly(self):
        from s90_lanes.predicate import decode_boundary
        from s90_lanes.predicate.boundary import propose_boundary
        from s90_lanes.predicate.boundary_diagnostics import predicate_stages

        for text, last in [("🧵我也是。换个话题，我也是。", None),
                           ("🧵我也是。换个话题，小吴买了水果。", "买")]:
            turns = [dict(speaker="A", text="我喜欢旅行。"), dict(speaker="B", text=text),
                     dict(speaker="A", text="我也是。")]
            result = decode_boundary(turns)
            echoes = [c["predicate"] for c in result["candidates"] if "echo" in c["evidence"]]
            self.assertEqual(echoes, [[1, 3, 5]] + ([[2, 1, 3]] if last else []))
            self.assertEqual([e["lemma"] for e in result["events"] if e["predicate"][0] == 2],
                             [last] if last else [])
            self.assertIn((1, 3, 5), predicate_stages(turns, project(result), propose_boundary))
            self.assertEqual(decode_boundary(turns[:2])["candidates"],
                             [c for c in result["candidates"] if c["predicate"][0] < 2])

    def test_disposal_needs_an_object_and_a_local_destination(self):
        for text, blocked in [
            ("他有一把钥匙藏在门后。", "藏在"), ("这把钥匙藏在门后。", "藏在"),
            ("把钥匙收好，纸条藏在门后。", "藏在"), ("把牌子🧵钉在墙上。", "钉在"),
            ("把钉在墙上的画收好。", "钉在"), ("请把卡片插进。", "插进"),
            ("他把海报贴在，后来又撤掉了。", "贴在"),
            ("准备将要打印到纸上。", "打印到"),
            ("把旧书放好换个话题纸条藏在门后。", "藏在"),
        ]:
            with self.subTest(text=text):
                self.assertNotIn(blocked, self.words(text))

    def test_package_decoder_replays_the_integrated_turn_lattice(self):
        from s90_lanes.predicate.boundary import propose_boundary
        from s90_lanes.predicate.boundary_diagnostics import predicate_stages

        turns = [dict(speaker="A", text="🪟我觉得需要整理房间。"),
                 dict(speaker="B", text="你把答案记录下来。")]
        decode = resolve("s90_lanes.predicate:decode_boundary", None)
        result = decode(turns)
        validate_result(result, turns)
        check_projection(result)
        self.assertEqual(result["provenance"]["route"], "boundary-integrated")
        stages = predicate_stages(turns, project(result), propose_boundary)
        self.assertTrue({(0, 3, 5), (0, 5, 7), (1, 4, 8)} <= stages.keys())
        self.assertEqual(set(stages), {tuple(c["predicate"]) for c in result["candidates"]})


class CandidateEntryTests(TestCase):
    def setUp(self):
        self.turns = [dict(speaker="A", text="🪟我喜欢旅行。"),
                      dict(speaker="B", text="我也是。换个话题。"),
                      dict(speaker="A", text="我也是。"),
                      dict(speaker="B", text="她把图纸保存到桌面。")]

    def candidates(self, turns, **options):
        from s90_lanes.predicate import predict_candidates

        return predict_candidates(turns, route="boundary-integrated", **options)

    def test_candidate_view_shares_search_and_active_boundaries(self):
        from s90_lanes.argument.spans import Dialogue
        from s90_lanes.predicate import decode_boundary

        before = deepcopy(self.turns)
        expected = decode_boundary(self.turns)
        with patch("s90_lanes.predicate.api._models", side_effect=AssertionError("model fit")):
            rows = self.candidates(self.turns)
        self.assertEqual(self.turns, before)
        self.assertEqual(rows, [dict(span=c["predicate"], score=c["confidence"],
                                     kind=c["kind"], evidence=c["evidence"])
                                for c in expected["candidates"]])
        selected = {tuple(e["predicate"]) for e in expected["events"]}
        self.assertEqual({tuple(c["span"]) for c in rows if "fusion:alternative" not in c["evidence"]},
                         selected)
        frame = Dialogue(self.turns, rows)
        self.assertEqual(frame.by_turn[0], [(2, 4)])
        self.assertEqual(frame.by_turn[3], [(4, 7)])
        self.assertEqual([(r["span"], r["kind"]) for r in rows if "echo" in r["evidence"]],
                         [([1, 1, 3], "ellipsis")])
        self.assertEqual(rows[0]["kind"], "state")
        self.assertEqual(self.candidates(self.turns[:3]), [r for r in rows if r["span"][0] < 3])

    def test_scores_are_from_one_search_and_budget_preserves_active_candidates(self):
        from baselines.s89_b.ranker import Ranker

        with patch.object(Ranker, "predicate", autospec=True, side_effect=Ranker.predicate) as score:
            rows = self.candidates(self.turns)
            self.assertEqual(score.call_count, len(rows))
        self.assertTrue(all(0 < r["score"] <= 1 for r in rows))
        alternatives = [r for r in rows if "fusion:alternative" in r["evidence"]]
        self.assertTrue(alternatives)
        self.assertTrue(all(r["score"] <= .45 for r in alternatives))
        active = [r for r in rows if r not in alternatives]
        self.assertEqual(self.candidates(self.turns, max_candidates=len(active)), active)
        self.assertEqual(self.candidates(self.turns, threshold=.5),
                         [r for r in rows if r["score"] >= .5])
        self.assertEqual(self.candidates([dict(speaker="A", text="🌧️")]), [])
        for opts in (dict(threshold=-.1), dict(max_candidates=0)):
            with self.assertRaises(ValueError):
                self.candidates(self.turns, **opts)

    def test_dialogue_projection_has_only_the_turn_lattice_cap_by_default(self):
        turns = [dict(speaker="A", text="我买花。" * 50)] * 3
        rows = self.candidates(turns)
        self.assertEqual(Counter(r["span"][0] for r in rows), {0: 40, 1: 40, 2: 40})

    def test_instrumented_proposer_does_not_change_topic_reset_or_rerun_turns(self):
        from s90_lanes.predicate.boundary import propose_boundary

        expected = self.candidates(self.turns)
        with patch("s90_lanes.predicate.boundary.propose_boundary", wraps=propose_boundary) as traced:
            self.assertEqual(self.candidates(self.turns), expected)
            self.assertEqual(traced.call_count, len(self.turns))
            self.assertIsNone(traced.call_args_list[2].args[1])


class PredictorTests(TestCase):
    def setUp(self):
        self.predict = resolve("s90_lanes.predicate.boundary_predictor:predict", None)
        self.turns = [{"speaker": "A", "text": "🧵我锉不平。"},
                      {"speaker": "B", "text": "小叶昨天买了花瓶。"},
                      {"speaker": "A", "text": "她又摔坏了。"}]

    def test_original_offsets_prefix_and_sources(self):
        before = deepcopy(self.turns)
        result = self.predict(self.turns)
        self.assertEqual(before, self.turns)
        validate_result(result, before)
        check_projection(result)
        self.assertIn([0, 3, 6], [item["predicate"] for item in result["candidates"]])
        self.assertTrue(result["events"])
        self.assertEqual(result["diagnostics"]["route"], "boundary")
        for name in ("candidates", "events", "triples", "argument_candidates", "entities"):
            for item in result[name]:
                for record in [item, *item.get("arguments", [])]:
                    self.assertEqual(record["provenance"]["route"], "boundary")
            if name != "entities":
                self.assertEqual([item for item in result[name] if item["predicate"][0] < 2],
                                 self.predict(before[:2])[name])

    def test_same_search_with_original_proposer(self):
        expected = decode_dialogue(self.turns, route="external_b")
        control = _decode(self.turns, partial(lattice.propose, explore=True), "control")
        self.assertEqual(project(control), project(expected))
        self.assertEqual(decode_dialogue(self.turns)["events"], expected["events"])

    def test_interior_is_opt_in_and_uses_the_original_utf16_offsets(self):
        turns = [{"speaker": "A", "text": "🪟风把纸窗刮破了。"}]
        alternate = resolve("s90_lanes.predicate.boundary_predictor:predict_interior", None)
        original = self.predict(turns)
        result = alternate(turns)
        check_projection(result)
        self.assertEqual(result["provenance"]["route"], "boundary-interior")
        self.assertNotIn([0, 6, 7], [c["predicate"] for c in original["candidates"]])
        self.assertIn([0, 6, 7], [c["predicate"] for c in result["candidates"]])
        self.assertEqual(original, self.predict(turns))

    def test_validates_input_and_accepts_no_event(self):
        with self.assertRaises(ContractError):
            self.predict([{"speaker": "A", "text": "  "}])
        result = self.predict([{"speaker": "A", "text": "👏"}])
        self.assertEqual(result["events"], [])
        self.assertEqual(result["candidates"], [])


class DiagnosticTests(TestCase):
    def test_overlapping_cues_reach_different_stages_at_utf16_offsets(self):
        from s90_lanes.predicate.boundary_diagnostics import predicate_stages
        from s90_lanes.predicate.boundary_predictor import predict

        turns = [{"speaker": "A", "text": "🪴我喜欢看书，再去买花。"}]
        stages = predicate_stages(turns, project(predict(turns)), propose)
        self.assertEqual(stages[0, 3, 5], "selected")       # 喜欢
        self.assertEqual(stages[0, 5, 6], "pruned")         # 看
        self.assertEqual(stages[0, 5, 7], "path_or_frame")  # 看书
        self.assertEqual(stages[0, 9, 10], "cut")           # 去

    def test_missing_rejected_and_selected_are_disjoint_by_position(self):
        from s90_lanes.predicate.boundary_diagnostics import gold_stages

        turns = [{"speaker": "A", "text": "🪴我买了花。"}, {"speaker": "B", "text": "我锉不平。"}]
        actual = project(decode_dialogue(turns, route="external_b"))
        offered = {tuple(c["predicate"]) for c in actual["candidates"]}
        selected = {tuple(e["predicate"]) for e in actual["events"]}
        self.assertTrue(selected < offered)
        self.assertNotIn((1, 1, 4), offered)
        targets = offered | {(1, 1, 4)}
        row = dict(turns=turns, gold=dict(events=[dict(predicate=list(p)) for p in targets]))
        counts = Counter(gold_stages([row], [actual], partial(lattice.propose, explore=True)))
        self.assertEqual(counts["missing"], 1)
        self.assertEqual(counts["selected"], len(selected))
        self.assertEqual(sum(counts.values()), len(targets))
        self.assertEqual(counts["cut"] + counts["pruned"] + counts["path_or_frame"],
                         len(offered - selected))

    def test_diagnosis_refuses_a_mismatched_search(self):
        from s90_lanes.predicate.boundary_diagnostics import predicate_stages

        turns = [{"speaker": "A", "text": "我把茶壶擦干净了。"}]
        actual = project(decode_dialogue(turns, route="external_b"))
        with self.assertRaisesRegex(ValueError, "replay"):
            predicate_stages(turns, actual, lambda t, p: [])
