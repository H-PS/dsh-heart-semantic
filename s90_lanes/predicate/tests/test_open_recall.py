"""Regression tests for the integrated proposal lattice."""
from unittest import TestCase

from s90_lanes.predicate import decode_boundary
from s90_lanes.predicate.boundary import propose_boundary


class OpenFrameTests(TestCase):
    def test_open_alternatives_are_original_spans_with_independent_evidence(self):
        for text, word, signal in (
            ("🌊潮水很浅。", "很浅", "degree"), ("这边的云特别多啊。", "特别多", "degree"),
            ("涂层比较薄了。", "比较薄", "degree"), ("他是新邻居。", "是", "copula"),
            ("她是医生。", "是", "copula"), ("小孙是老师。", "是", "copula"),
            ("🧾这张票是真的吗？", "是", "copula"), ("小方可能缝了外套。", "缝了", "aspect_span"),
            ("我锉了木板。", "锉了", "aspect_span"), ("她忘了。", "忘了", "aspect_span"),
        ):
            with self.subTest(text=text):
                cues = propose_boundary(text)
                start = text.index(word)
                self.assertEqual([(c.start, c.end, c.word, c.kind) for c in cues if signal in c.signals],
                                 [(start, start + len(word), word, "open")])
                if signal == "aspect_span":
                    self.assertIn(word[:-1], {c.word for c in cues})
        self.assertIn("快", {c.word for c in propose_boundary("她跑得很快。")})

    def test_no_open_frame_for_connectives_names_quantities_or_incomplete_clauses(self):
        for text in ("真的。很。很了。", "真是。", "很多人。", "小蓝很高兴。", "小是问好。",
                     "要是下雨。", "他是不是老师？", "她不是老师。", "我也是。", "他还是会去的。",
                     "但是他是否同意？", "于是就走。", "是的。", "她是。", "她，是医生。",
                     "我请了假。", "我见了面。", "她买了灯泡。", "我累了。", "她锉，两块木板。",
                     "我锉了三块木板。", "我锉🪵了木板。"):
            with self.subTest(text=text):
                extras = {"copula", "degree", "aspect_span"}
                self.assertFalse([c for c in propose_boundary(text) if extras.intersection(c.signals)])

    def test_open_span_budget_prioritizes_distinct_supported_mentions(self):
        prefix = "她买花，" * 70
        text = prefix + "乌云很多。那张票是我的。她忘了会场。"
        cues = propose_boundary(text)
        self.assertEqual(len(cues), 40)
        self.assertEqual(len({(c.start, c.end) for c in cues}), 40)
        self.assertTrue({"很多", "是", "忘", "忘了"} <= {c.word for c in cues if c.start >= len(prefix)})


class SeparatedSpanTests(TestCase):
    def test_bounded_measures_remain_in_the_original_activity(self):
        from s90_lanes.predicate.boundary import propose

        for word in ("见了一面", "打了个电话", "打过两次电话", "见过几次面", "打个电话",
                     "散了会儿步", "请了三天假", "吃了顿饭", "唱了两首歌", "洗了个澡",
                     "开了一场会", "睡了一觉", "聊了一会儿天", "上过两节课", "帮了个忙"):
            with self.subTest(word=word):
                prefix = "📞昨晚小叶"
                text = prefix + word + "之后又出门。"
                cues = propose_boundary(text)
                matches = [(c.start, c.word) for c in cues if "separable" in c.signals]
                self.assertEqual(matches, [(len(prefix), word)])
                self.assertNotIn(word, {c.word for c in propose(text, interior=True)})
                self.assertFalse([c for c in cues if "aspect_span" in c.signals])
                self.assertIn("出门", {c.word for c in cues})

    def test_measures_require_matching_activity_and_a_real_end(self):
        for text in ("他打了个电话卡的号码。", "上了两节课本。", "他唱了两本歌。",
                     "我打了三天电话。", "我见了她一面。", "我请了两天年假。",
                     "她洗了，个澡。", "他散了会儿🌿步。", "我打了小吴电话。",
                     "我开了昨天的会。", "开了几次班会。", "她打了个很长的电话。"):
            with self.subTest(text=text):
                self.assertFalse([c.word for c in propose_boundary(text) if "separable" in c.signals])

    def test_direction_after_aspect_prefers_a_complete_stem(self):
        for text, word, stem in (
            ("🪵他把木头搬了回来。", "搬了回来", "搬"),
            ("她把笔记记录了下来。", "记录了下来", "记录"),
            ("杯子摔了下来。", "摔了下来", "摔"),
            ("我走了出去。", "走了出去", "走"),
            ("它刚滚了出去。", "滚了出去", "滚"),
        ):
            with self.subTest(text=text):
                cues = propose_boundary(text)
                self.assertEqual([c.word for c in cues if "direction_gap" in c.signals], [word])
                self.assertIn(stem, {c.word for c in cues})
                self.assertNotIn(stem + "了", {c.word for c in cues})
        for text in ("我看了过去的照片。", "她买了回来的票。", "记录了，下来吧。",
                     "我走了又出去。", "她拿了走。", "他忙了起来。", "他走了🪵出去。"):
            self.assertFalse([c for c in propose_boundary(text) if "direction_gap" in c.signals], text)

    def test_exported_spans_survive_utf16_and_keep_the_independent_head(self):
        turns = [dict(speaker="A", text="📞我打了个电话。")]
        result = decode_boundary(turns)
        cues = {tuple(c["predicate"]): c for c in result["candidates"]}
        self.assertIn("separable", cues[0, 3, 8]["evidence"])
        self.assertIn("lex", cues[0, 3, 4]["evidence"])
        self.assertLessEqual(len(cues), 3)

    def test_repeated_verbs_keep_both_readings_but_never_an_aspect_fragment(self):
        for word in ("看一看", "擦了擦", "想一想", "试一试", "敲了敲"):
            with self.subTest(word=word):
                cues = propose_boundary("请" + word + "窗户。")
                self.assertIn((1, word), {(c.start, c.word) for c in cues})
                self.assertIn((1, word[0]), {(c.start, c.word) for c in cues})
                self.assertNotIn(word[:2], {c.word for c in cues})
        for text in ("他有一台。", "第一天。", "山一山。", "看了，看。", "小看看一眼。", "看🧾一看。"):
            self.assertFalse([c for c in propose_boundary(text) if "reduplication" in c.signals], text)

    def test_new_activity_types_share_the_existing_cap(self):
        text = "我洗了个澡。" * 80 + "记录了下来。看一看。请了三天假。"
        cues = propose_boundary(text)
        self.assertEqual(len(cues), 40)
        self.assertEqual(cues, sorted(cues, key=lambda c: (c.end, c.start)))
        self.assertEqual(cues, propose_boundary(text))
        self.assertTrue({"洗", "洗了个澡", "记录了下来", "看一看", "请了三天假"} <= {c.word for c in cues})


class EllipsisTests(TestCase):
    def replies(self, *texts):
        from s90_lanes.predicate import predict_candidates

        turns = [dict(speaker="AB"[i % 2], text=text) for i, text in enumerate(texts)]
        return [c for c in predict_candidates(turns, route="boundary-integrated")
                if "modal_reply" in c["evidence"]]

    def test_aligned_modal_replies_are_grounded_even_without_an_accepted_event(self):
        for question, answer, span in (
            ("你能修伞吗？", "能。", [1, 0, 1]), ("你会修车吗？", "我会。", [1, 1, 2]),
            ("你能把门打开吗？", "📦可以啊！", [1, 2, 4]), ("要不要吃饭？", "要。", [1, 0, 1]),
            ("你还想去吗？", "想。", [1, 0, 1]), ("你愿意帮忙吗？", "我愿意。", [1, 1, 3]),
            ("你可不可以修伞？", "可以！", [1, 0, 2]),
        ):
            with self.subTest(answer=answer):
                rows = self.replies(question, answer)
                self.assertEqual([(c["span"], c["kind"]) for c in rows], [(span, "ellipsis")])
                self.assertNotIn("echo", rows[0]["evidence"])
                self.assertIn("fusion:alternative", rows[0]["evidence"])

    def test_additive_modals_need_a_recent_antecedent_and_a_complete_reply(self):
        for word in ("也能", "也可以", "也想", "也愿意"):
            reply = "🧵我" + word + "啊。"
            rows = self.replies("我会修车。", reply)
            self.assertEqual([(c["span"], c["kind"]) for c in rows], [([1, 3, 3 + len(word)], "ellipsis")])
            self.assertFalse(self.replies(reply))
        for reply in ("我也能修车。", "我也想了想。", "我也不能。", "我也想吗？", "她说：“我也想。”",
                      "换个话题，我也能。", "我也，能。", "小也能。"):
            self.assertFalse(self.replies("我会修车。", reply), reply)
        for prior in ("我没修车。", "我听说他修车。", "我会修车。换个话题。"):
            self.assertFalse(self.replies(prior, "我也能。"), prior)
        self.assertFalse(self.replies("我会修车。", "嗯。", "我也能。"))
        cues = propose_boundary("我也可以。", {"kind": "action"})
        self.assertEqual({c.word for c in cues}, {"也可以", "可以"})

    def test_bare_modal_does_not_borrow_unrelated_questions(self):
        for question in ("我能修车。", "你想吃什么？", "你能修车吗？今天几号？", "会议结束了吗？",
                         "她说：“你能修车吗？”", "能量够吗？", "你能修车吗？换个话题。"):
            self.assertFalse(self.replies(question, "能。"), question)
        self.assertFalse(self.replies("你能修车吗？", "能吗？"))
        self.assertFalse(self.replies("你能修车吗？", "嗯。", "能。"))
        same = [dict(speaker="A", text=t) for t in ("你能修车吗？", "能。")]
        self.assertFalse([c for c in decode_boundary(same)["candidates"] if "modal_reply" in c["evidence"]])

    def test_optional_question_requires_a_real_modal_and_does_not_rewrite_history(self):
        from copy import deepcopy

        previous = {"kind": "action", "predicate": (0, 1, 2)}
        original = deepcopy(previous)
        for question, answer in (("要是明天下雨呢？", "要。"), ("想法不错吗？", "想。"),
                                 ("你能修车吗？你会开车吗？", "能。"), ("他问，你能修车吗？", "能。")):
            with self.subTest(question=question):
                cues = propose_boundary(answer, previous, question=question)
                self.assertFalse([c for c in cues if "modal_reply" in c.signals])
        self.assertEqual(previous, original)

    def test_replay_is_causal_and_does_not_replace_the_existing_echo(self):
        from s90_lanes.eval.worker import project
        from s90_lanes.predicate.boundary_diagnostics import predicate_stages

        turns = [dict(speaker="A", text="你能修伞吗？"), dict(speaker="B", text="🪡能。"),
                 dict(speaker="A", text="我喜欢旅行。"), dict(speaker="B", text="我也是。")]
        result = decode_boundary(turns)
        prefix = decode_boundary(turns[:2])
        self.assertEqual(prefix["candidates"], [c for c in result["candidates"] if c["predicate"][0] < 2])
        self.assertFalse([e for e in prefix["events"] if e["predicate"][0] == 1])
        self.assertIn((1, 2, 3), predicate_stages(turns, project(result), propose_boundary))
        self.assertEqual([e["lemma"] for e in result["events"] if e["predicate"][0] == 3], ["喜欢"])


class PublicResearchDevTests(TestCase):
    def test_integrated_lattice_covers_the_research_dev_predicates(self):
        from s90_lanes.predicate.boundary_diagnostics import _research_dev

        rows = _research_dev()
        self.assertTrue(rows)
        for row in rows:
            result = decode_boundary(row["turns"])
            proposed = {tuple(c["predicate"]) for c in result["candidates"]}
            gold = {tuple(e["predicate"]) for e in row["gold"]["events"]}
            self.assertFalse(gold - proposed, row["id"])
