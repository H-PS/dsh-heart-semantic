from __future__ import annotations

from copy import deepcopy
import unittest

from s90_integrated.schema import ContractError, validate_span

from .scope import proposition_scope


def _span(text, word, occurrence=0, turn=0):
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(word, start + 1)
    offset = len(text[:start].encode("utf-16-le")) // 2
    return [turn, offset, offset + len(word.encode("utf-16-le")) // 2]


class PropositionScopeTest(unittest.TestCase):
    def check(self, text, word, occurrence=0, *, neg=(), quote=(), hyp=(), double=False):
        turns = [{"speaker": "A", "text": text}]
        result = proposition_scope(turns, _span(text, word, occurrence))
        self.assertIs(result["negated"], bool(neg) and not double, (text, word, result))
        self.assertIs(result["quoted"], bool(quote), (text, word, result))
        self.assertIs(result["hypothetical"], bool(hyp), (text, word, result))
        self.assertIs(result["double_negation"], double, (text, word, result))
        encoded = text.encode("utf-16-le")
        for flag, cues in (("negated", neg), ("quoted", quote), ("hypothetical", hyp)):
            spans = result["evidence"][flag]
            self.assertEqual(spans, sorted(spans))
            actual = []
            for span in spans:
                turn, start, end = validate_span(span, turns)
                self.assertEqual(turn, 0)
                actual.append(encoded[2 * start:2 * end].decode("utf-16-le"))
            self.assertEqual(actual, list(cues), (text, word, flag))

    def test_utf16_repeated_cues_are_local_and_do_not_mutate_inputs(self):
        text = "没锁门。🍂她说：“如果🦊没锁门，我就回去。”我锁了。"
        turns = [{"speaker": "A", "text": "如果他说我没去"}, {"speaker": "B", "text": text}]
        predicate = _span(text, "锁", 1, 1)
        snapshot = deepcopy((turns, predicate))
        result = proposition_scope(turns, predicate)
        self.assertEqual(set(result), {"negated", "quoted", "hypothetical", "evidence", "double_negation"})
        self.assertEqual(result["evidence"], {
            "negated": [_span(text, "没", 1, 1)],
            "quoted": [_span(text, marker, turn=1) for marker in ("说", "“", "”")],
            "hypothetical": [_span(text, "如果", turn=1)],
        })
        self.assertEqual((turns, predicate), snapshot)
        result["evidence"]["negated"].clear()
        self.assertTrue(proposition_scope(turns, predicate)["evidence"]["negated"])
        self.check(text, "回去", quote=("说", "“", "”"), hyp=("如果",))
        self.check(text, "锁", 2)

    def test_matrix_and_reported_negation_are_distinct(self):
        text = "他没说她没搬家，我倒是搬了。"
        self.check(text, "说", neg=("没",))
        self.check(text, "搬家", neg=("没",), quote=("说",))
        self.check(text, "搬", 1)
        self.check("她并非说我不来。", "来", neg=("不",), quote=("说",))
        self.check("我没听说他辞职了。", "辞职", quote=("听说",))
        self.check("我不知道他到了。", "到")

    def test_quote_layers_close_independently(self):
        text = "她说：“我念了『别动』就停了。”我也动了。"
        self.check(text, "动", neg=("别",), quote=("说", "“", "『", "』", "”"))
        self.check(text, "停", quote=("说", "“", "”"))
        self.check(text, "动", 1)
        self.check("他没说“要走”就离开了", "离开")
        self.check("“没走”是她说的。", "说")
        for left, right in (("「", "」"), ("‘", "’"), ('"', '"'), ("'", "'")):
            phrase = f"{left}别动。等我！{right}我动了。"
            self.check(phrase, "等", quote=(left, right))
            self.check(phrase, "动", 1)
        self.check("他写了 don't 然后离开。", "离开")

    def test_reporting_verb_and_content_across_pause(self):
        for phrase, cue in (("老郑说，车到了", "说"), ("她告诉我：车到了", "告诉我"),
                            ("据报道，车到了", "据报道"), ("邻居提到车到了", "提到")):
            self.check(phrase, "到", phrase.count("到") - 1, quote=(cue,))
        self.check("他告诉我他搬了。", "告诉")
        self.check("听说她到了，我去接她。", "接")
        self.check("她说完便去接他。", "接")
        for prefix in ("说真的", "说实话", "老实说", "说白了", "小说里", "说明书上", "说不定"):
            self.check(prefix + "他会画画。", "画画")

    def test_condition_reaches_result_but_not_next_statement(self):
        text = "如果桥没修好，我们就绕路，我昨天走过这里。"
        self.check(text, "修好", neg=("没",), hyp=("如果",))
        self.check(text, "绕路", hyp=("如果",))
        self.check(text, "走过")
        self.check("若她不来我就走。", "走", hyp=("若",))
        self.check("除非开门，否则我不进去。", "进去", neg=("不",), hyp=("除非",))
        self.check("她说：要是下雪，车就停运。", "停运", quote=("说",), hyp=("要是",))
        self.check("下雪的话，车会停运。", "下雪", hyp=("的话",))
        self.check("下雪的话，车会停运。", "停运", hyp=("的话",))
        self.check("先走吧，如果他打来就告诉我。", "走")
        self.check("主要是车坏了。", "坏")
        self.check("我打算明天去。", "去")

    def test_discontinuities_stop_all_three_flags(self):
        for boundary in ("。", "！", "?", "；", ";", "\n", "……", "——", "但是", "，其实", "，而是"):
            with self.subTest(boundary=boundary):
                self.check("他说如果不去" + boundary + "我去了。", "去", 1)
        self.check("我没有打车而是骑车去的。", "骑车")
        self.check("我没买却借了书。", "借")
        self.check("买了，不是借的。", "买")

    def test_double_negation_retains_exact_operators(self):
        for prefix, cues in (("不是没", ("不是", "没")), ("并非没有", ("并非", "没有")),
                             ("并不是不想", ("并不是", "不")), ("不得不", ("不", "不")),
                             ("从来没有不", ("从来没有", "不")), ("不能不", ("不", "不"))):
            self.check("我" + prefix + "帮忙。", "帮忙", neg=cues, double=True)
        self.check("她没吃没喝。", "喝", neg=("没",))
        self.check("不是没去，是没碰见。", "碰见", neg=("没",))
        self.check("她说‘我并非不愿去’。", "去", neg=("并非", "不"), quote=("说", "‘", "’"), double=True)

    def test_negation_is_not_a_character_search(self):
        for phrase in ("别人都", "他特别想", "不但会", "不仅能", "不妨", "要不咱们", "小莫打算", "未来也能", "不知不觉就"):
            self.check(phrase + "唱歌。", "唱歌")
        self.check("有没有寄信？", "寄信")
        self.check("你去不去？", "去", 1)
        self.check("我还没有把旧钥匙还给他。", "还给", neg=("没有",))
        self.check("窗户关不上。", "关", neg=("不",))
        self.check("我听不懂。", "听不懂", neg=("不",))
        self.check("她没吃。", "没吃", neg=("没",))
        self.check("你别再跑了。", "跑", neg=("别",))

    def test_limited_context_and_turn_isolation(self):
        text = "他说如果不" + "风" * 5000 + "🌍没开门" + "雨" * 5000
        self.check(text, "开门", neg=("没",))
        turns = [{"text": "她说：“要是今天不"}] * 50 + [{"text": "出发。"}]
        self.assertFalse(any(proposition_scope(turns, [50, 0, 2])["evidence"].values()))

    def test_invalid_utf16_predicates_fail_closed(self):
        for span in ([0, 1, 2], [0, 0, 1], [0, 2, 2], [0, 3, 9], [-1, 0, 2], [0, False, 2], [0, 3]):
            with self.subTest(span=span), self.assertRaises(ContractError):
                proposition_scope([{"text": "🍋来了"}], span)


class TrackedDialogueTest(unittest.TestCase):
    def run_tracked(self, texts, targets, speakers=None, max_events=8, context=None):
        from s90_lanes.crossturn.api import resolve
        from .api import decode
        turns = [dict(text=text, speaker=(speakers[index] if speakers else "A"))
                 for index, text in enumerate(texts)]
        candidates, arguments = [], []
        for index, predicate, roles in targets:
            span = _span(texts[index], predicate, turn=index)
            candidates.append(dict(predicate=span, confidence=.95, status="candidate"))
            for role, (turn, word) in roles.items():
                arguments.append(dict(role=role, span=_span(texts[turn], word, turn=turn),
                                      predicate=span, confidence=.95))
        if context is None:
            context = resolve(turns, candidates, max_events=max_events)
        inputs = turns, candidates, arguments, context
        snapshot = deepcopy(inputs)
        result = decode(*inputs)
        self.assertEqual(snapshot, inputs)
        self.assertEqual(result["diagnostics"]["eligibility_scope"], "speaker_experience")
        return result["events"]

    def single(self, text, word, subject="我"):
        roles = dict(actor=(0, subject)) if subject else {}
        return self.run_tracked([text], [(0, word, roles)])[0]

    def test_all_flags_and_cue_spans_preserved_in_consumer_copy(self):
        from s90_lanes.integration.views import consumer_views
        text = '🌷小林说：“如果我没赶上，就不去。”'
        event = self.single(text, "去")
        self.assertTrue(event["quoted"] and event["negated"] and event["hypothetical"])
        self.assertFalse(event["memory_eligible"])
        self.assertEqual(event["factuality"], "not_asserted")
        self.assertEqual(event["source"], "reported")
        self.assertEqual(event["source_span"], _span(text, "小林"))
        self.assertEqual(event["attribution"]["claim_source"], "quoted_other")
        self.assertEqual(event["attribution"]["evidence"]["negated"], [_span(text, "不")])
        self.assertEqual(event["attribution"]["evidence"]["hypothetical"], [_span(text, "如果")])
        views = consumer_views(dict(events=[event], candidates=[], argument_candidates=[]),
                               [dict(text=text, speaker="A")], self_speaker="A", threshold=.6)
        self.assertEqual(views["life"]["events"], [])
        with self.assertRaises(TypeError):
            views["core"]["events"][0]["attribution"]["evidence"]["hypothetical"].clear()

    def test_source_requires_an_explicit_adjacent_mention(self):
        for text, name in (("小王告诉我他迟到。", "小王"), ("🌍老徐昨天说过他迟到。", "老徐"),
                           ("物业群里说他迟到。", "物业群"), ("我听老李说他迟到。", "老李"),
                           ("小林说：“老郑说他迟到。”", "老郑")):
            event = self.single(text, "迟到", None)
            self.assertEqual(event["source_span"], _span(text, name), text)
            self.assertFalse(event["memory_eligible"])
        for text in ("听说我迟到。", "据说我迟到。", "＂我迟到。＂", "小林说：“听说我迟到。”"):
            event = self.single(text, "迟到")
            self.assertTrue(event["quoted"])
            self.assertNotIn("source_span", event)

    def test_ellipsis_and_double_negation_are_distinct_from_actuality(self):
        event = self.single("她说没有。", "没有", "她")
        self.assertTrue(event["quoted"] and event["negated"])
        self.assertFalse(event["memory_eligible"])
        event = self.single("我不是没去。", "去")
        self.assertFalse(event["negated"])
        self.assertTrue(event["attribution"]["cues"]["double_negation"])
        self.assertTrue(event["memory_eligible"])
        event = self.single("我并非不想去。", "去")
        self.assertFalse(event["negated"])
        self.assertFalse(event["memory_eligible"])

    def test_only_the_local_first_person_subject_is_eligible(self):
        self.assertTrue(self.single("我吃了饭。你明天去吗？", "吃")["memory_eligible"])
        self.assertFalse(self.single("他吃了饭。", "吃", "他")["memory_eligible"])
        self.assertFalse(self.single("吃了饭。", "吃", None)["memory_eligible"])
        self.assertFalse(self.single("他说“我”指的是他，后来吃了饭。", "吃")["memory_eligible"])
        self.assertFalse(self.single("我回了家，她吃了饭。", "吃")["memory_eligible"])
        for roles in (dict(actor=(0, "我")), dict(actor=(1, "我"), time=(0, "去年"))):
            event, = self.run_tracked(["我去年回了家。", "我吃了饭。"], [(1, "吃", roles)], ["A", "B"])
            self.assertFalse(event["memory_eligible"])

    def test_same_speaker_revocation_survives_eviction_and_preserves_replacement(self):
        targets = [(0, "买", dict(actor=(0, "我"))), (1, "买", dict(actor=(1, "我"))),
                   (2, "来", {}), (3, "去", {})]
        turns = ["我买了书。", "更正，我买了花。", "他来了。", "她去了。"]
        old, new, *_ = self.run_tracked(turns, targets, max_events=2)
        self.assertEqual(old["factuality"], "not_asserted")
        self.assertTrue(old["retracted"])
        self.assertEqual(old["revision_provenance"]["span"], _span(turns[1], turns[1], turn=1))
        self.assertFalse(old["memory_eligible"])
        self.assertTrue(new["memory_eligible"])

    def test_cancellation_requires_same_turn_source_and_topic(self):
        target = [(0, "买", dict(actor=(0, "我")))]
        event, = self.run_tracked(["我买了书。", "撤销。"], target)
        self.assertTrue(event["cancelled"])
        self.assertFalse(event["memory_eligible"])
        for text, speaker in (("撤销。", "B"), ("换个话题，撤销。", "A"), ("他说撤销。", "A"),
                              ("如果撤销呢？", "A")):
            event, = self.run_tracked(["我买了书。", text], target, ["A", speaker])
            self.assertTrue(event["memory_eligible"], text)
            self.assertNotIn("revision_provenance", event)

    def test_ambiguous_context_cannot_rewrite_factuality(self):
        targets = [(0, "买", dict(actor=(0, "我")))]
        for control in ("是今天。", "我取消了预约。", "我没取消。", "我应该取消吗？"):
            event, = self.run_tracked(["我买了书。", control], targets)
            self.assertFalse(event["revision_provenance"]["confirmed"], control)
            self.assertFalse(event["memory_eligible"])
            self.assertEqual(event["factuality"], "asserted")
        context = dict(revisions=[dict(type="cancel", predicate=[0, 1, 2], span=[1, 0, 30], turn=1)])
        event, = self.run_tracked(["我买了书。", "撤销。"], targets, context=context)
        self.assertNotIn("revision_provenance", event)

    def test_new_clause_with_cancellation_does_not_lose_its_own_assertion(self):
        event = self.single("我取消了车票，随后我买了船票。", "买")
        self.assertEqual(event["factuality"], "asserted")
        self.assertNotIn("cancelled", event)

    def test_diagnostic_rank_alternatives_do_not_change_frame_confidence(self):
        from .api import _frame_confidence
        candidate = dict(confidence=.7)
        selected = [dict(joint_score=.9)]
        rejected = [dict(evidence=["rank:role-v3"], joint_score=.02)] * 20
        original = _frame_confidence(candidate, selected, [])
        self.assertEqual(_frame_confidence(candidate, selected, rejected), original)
        rejected.append(dict(evidence=["rank:role-v3"], joint_score=.79))
        self.assertLess(_frame_confidence(candidate, selected, rejected), original)

    def test_long_reported_speech_never_grants_personal_memory(self):
        self.assertFalse(self.single("邻居说：“" + "风" * 250 + "我买了书。”", "买")["memory_eligible"])
        self.assertTrue(self.single("“风”停了。我买了书。", "买")["memory_eligible"])

    def test_incremental_tracker_provenance_still_blocks_a_superseded_event(self):
        from s90_lanes.crossturn.api import CrossTurnTracker
        tracker = CrossTurnTracker()
        tracker.feed(0, "A", "我买了书。", [dict(predicate=[0, 1, 2])])
        tracker.feed(1, "A", "撤销。")
        event, = self.run_tracked(["我买了书。", "撤销。"], [(0, "买", dict(actor=(0, "我")))],
                                  context=tracker.snapshot())
        self.assertTrue(event["cancelled"])
        self.assertFalse(event["memory_eligible"])

    def test_future_question_does_not_establish_a_plan(self):
        event = self.single("我明天要去吗？", "去")
        self.assertEqual(event["factuality"], "unknown")
        self.assertFalse(event["memory_eligible"])

    def test_correction_is_distinct_from_negating_the_prior_action(self):
        events = self.run_tracked(["我买了书。", "不是书，是杂志。"], [(0, "买", dict(actor=(0, "我")))])
        self.assertTrue(events[0]["retracted"])
        self.assertFalse(events[0]["negated"])
