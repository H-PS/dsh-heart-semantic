"""Causal reply anchors on the integrated predicate route."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from baselines.s89_b.ranker import Ranker
from s90_lanes.eval.worker import project
from s90_lanes.predicate import decode_boundary, predict_candidates
from s90_lanes.predicate.boundary import propose, propose_boundary
from s90_lanes.predicate.boundary_diagnostics import predicate_stages


def _turns(*texts):
    return [dict(speaker="AB"[i % 2], text=text) for i, text in enumerate(texts)]


def _echoes(text, previous):
    return [(c.start, c.word, c.kind) for c in propose_boundary(text, previous) if "echo" in c.signals]


class EchoTests(TestCase):
    def test_whole_reply_is_one_visible_predicate(self):
        previous = dict(kind="mental", predicate=(0, 1, 3))
        for text, word in (
            ("🧵我也一样啊。", "也一样"), ("她也如此！", "也如此"),
            ("我们同样如此。", "同样如此"), ("嗯，我也是这样。", "也是这样"),
            ("昨天小吴也一样。", "也一样"), ("我跟你一样。", "一样"),
            ("她也要。", "也要"), ("我也会！", "也会"), ("我也。", "也"),
            ("我也是。换个话题。", "也是"),
        ):
            with self.subTest(text=text):
                start = text.index(word)
                self.assertEqual(_echoes(text, previous), [(start, word, "mental")])
                self.assertFalse(_echoes(text, None))
                cuts = [c.word for c in propose_boundary(text, previous)
                        if c.start < start + len(word) and c.end > start]
                self.assertEqual(cuts, [word])

    def test_do_not_copy_a_verb_into_an_independent_clause_or_a_quote(self):
        previous = dict(kind="action")
        for text in ("我也是医生。", "我也是昨天才知道的。", "我也一样喜欢。", "一样的颜色。",
                     "两件外套一样贵。", "我也要去。", "我也一样吗？", "他问我是不是也会。",
                     "她说：“我也是。”", "要是我也一样呢？", "我不是也会？", "换个话题，我也是。",
                     "你先走。我也是。", "小也是。", "谁也是。"):
            with self.subTest(text=text):
                self.assertFalse(_echoes(text, previous))
        self.assertIn("喜欢", {c.word for c in propose_boundary("我也一样喜欢。", previous)})
        self.assertTrue(any("echo" in c.signals for c in propose("我也是昨天才知道的。", previous)))

    def test_no_asserted_echo_from_stale_reported_or_uncommitted_history(self):
        for flags in (dict(stale=True), dict(quoted=True), dict(negated=True),
                      dict(hypothetical=True), dict(factuality="unknown"),
                      dict(factuality="not_asserted"), dict(factuality="possible")):
            with self.subTest(flags=flags):
                self.assertFalse(_echoes("我也是。", dict(kind="action", **flags)))
        for history in (("我喜欢旅行。", "嗯。"), ("听说她修了车。",), ("如果我修了车。",),
                        ("我没修车。",), ("你修车了吗？",), ("我可能去旅行。",)):
            with self.subTest(history=history):
                result = decode_boundary(_turns(*history, "我也是。"))
                self.assertFalse([c for c in result["candidates"] if "echo" in c["evidence"]])
                self.assertFalse([e for e in result["events"] if e["predicate"][0] == len(history)])

    def test_antecedent_and_reply_have_independent_utf16_spans(self):
        turns = _turns("🪟我喜欢旅行。", "🧵我也一样啊。", "我买了书。")
        original = deepcopy(turns)
        result = decode_boundary(turns)
        self.assertEqual(turns, original)
        replies = [c for c in result["candidates"] if c["predicate"][0] == 1]
        self.assertEqual([(c["predicate"], c["kind"]) for c in replies], [([1, 3, 6], "ellipsis")])
        self.assertIn("antecedent:0:3:5", replies[0]["evidence"])
        self.assertEqual([(e["predicate"], e["lemma"]) for e in result["events"][:2]],
                         [([0, 3, 5], "喜欢"), ([1, 3, 6], "喜欢")])
        self.assertEqual(result["events"][:2], decode_boundary(turns[:2])["events"])
        self.assertEqual(predicate_stages(turns, project(result), propose_boundary)[1, 3, 6], "selected")
        view = predict_candidates(turns[:2], route="boundary-integrated")
        self.assertEqual(view[-1]["evidence"], replies[0]["evidence"])


class ProposalAnchorTests(TestCase):
    def test_selected_feeling_remains_a_full_echo(self):
        result = decode_boundary(_turns("🧩我很困倦。", "🌿我也是。"))
        self.assertEqual([(e["predicate"], e["lemma"]) for e in result["events"]],
                         [([0, 4, 5], "困"), ([1, 3, 5], "困")])
        self.assertIn("antecedent:0:4:5", result["candidates"][-1]["evidence"])

    def test_unselected_predicate_supports_a_reply_without_creating_a_frame(self):
        for text, word in (("🧩我相信她。", "相信"), ("🧩我需要工具。", "需要"),
                           ("🧩我很瘦。", "很瘦")):
            with self.subTest(text=text):
                turns = _turns(text, "🌿我也是。")
                result = decode_boundary(turns)
                self.assertFalse(result["events"])
                self.assertFalse(result["argument_candidates"])
                self.assertFalse(result["triples"])
                start = text.index(word) + 1
                self.assertIn([0, start, start + len(word)], [c["predicate"] for c in result["candidates"]])
                replies = [c for c in result["candidates"] if c["predicate"][0] == 1]
                self.assertEqual([(r["predicate"], r["kind"]) for r in replies], [([1, 3, 5], "ellipsis")])
                self.assertIn(f"antecedent:0:{start}:{start + len(word)}", replies[0]["evidence"])
                self.assertIn("reply_only", replies[0]["evidence"])
                self.assertIn("fusion:alternative", replies[0]["evidence"])
                self.assertNotIn("echo", replies[0]["evidence"])

    def test_never_revive_an_old_winner_or_chain_two_unresolved_replies(self):
        turns = _turns("我喜欢旅行。", "我相信她。", "我也一样。", "我也是。")
        result = decode_boundary(turns)
        replies = [c for c in result["candidates"] if c["kind"] == "ellipsis"]
        self.assertEqual([r["predicate"] for r in replies], [[2, 1, 4]])
        self.assertIn("antecedent:1:1:3", replies[0]["evidence"])
        self.assertEqual(result["events"], decode_boundary(turns[:1])["events"])
        self.assertEqual(predicate_stages(turns, project(result), propose_boundary)[2, 1, 4], "reply_only")

    def test_reject_unsupported_ambiguous_and_out_of_scope_sources(self):
        for prior in ("我相信她，换个话题。", "我不相信她。", "她说我相信他。", "假如我相信他。",
                      "我相信她吗？", "我相信也需要她。", "我相信她。嗯。", "我和她。", "纸条。"):
            with self.subTest(prior=prior):
                result = decode_boundary(_turns(prior, "我也是。"))
                self.assertFalse([r for r in result["candidates"] if r["kind"] == "ellipsis"])

    def test_possible_mood_survives_as_proposal_only_and_is_scored_once(self):
        for text in ("我也是。", "我也一样。", "我也会。"):
            with self.subTest(text=text):
                turns = _turns("我可能去旅行。", text)
                with patch.object(Ranker, "predicate", autospec=True, side_effect=Ranker.predicate) as rank:
                    result = decode_boundary(turns)
                    self.assertEqual(rank.call_count, len(result["candidates"]))
                replies = [c for c in result["candidates"] if c["kind"] == "ellipsis"]
                self.assertEqual(len(replies), 1)
                self.assertIn("reply_only", replies[0]["evidence"])
                self.assertIn("fusion:alternative", replies[0]["evidence"])
                self.assertFalse([e for e in result["events"] if e["predicate"][0] == 1])

    def test_additive_modal_uses_only_the_immediate_proposal(self):
        for reply in ("我也能。", "我也想。", "我也可以。"):
            with self.subTest(reply=reply):
                turns = _turns("我相信她。", reply)
                rows = predict_candidates(turns, route="boundary-integrated")
                answers = [r for r in rows if r["kind"] == "ellipsis"]
                self.assertEqual([a["span"] for a in answers], [[1, 1, len(reply) - 1]])
                self.assertTrue({"antecedent:0:1:3", "reply_only", "modal_reply", "fusion:alternative"}
                                <= set(answers[0]["evidence"]))
                self.assertFalse(decode_boundary(turns)["events"])

    def test_one_turn_budget_causality_and_no_subject_guess_on_a_long_source(self):
        text = "我也一样。" + "我买了花。" * 70
        previous = dict(kind="open", proposal_only=True)
        cues = propose_boundary(text, previous)
        self.assertEqual(len(cues), 40)
        self.assertEqual([(c.word, c.kind) for c in cues if "reply_only" in c.signals], [("也一样", "open")])
        self.assertEqual(len({(c.start, c.end) for c in cues}), len(cues))
        self.assertEqual(cues, sorted(cues, key=lambda c: (c.end, c.start)))
        turns = _turns("我相信她。", "我也一样。", "我需要工具。", "我也是。")
        rows = predict_candidates(turns, route="boundary-integrated")
        self.assertEqual([r for r in rows if r["span"][0] < 2],
                         predict_candidates(turns[:2], route="boundary-integrated"))
        long_turns = _turns("我相信" + "她" * 70 + "。", "我也是。")
        self.assertFalse([r for r in decode_boundary(long_turns)["candidates"] if r["kind"] == "ellipsis"])


class NegativeReplyTests(TestCase):
    def test_visible_denial_is_anchored_but_cannot_assert_the_action(self):
        for question, verb, answer, word in (
            ("📮你寄信了吗？", "寄信", "🧵我还没呢。", "还没"),
            ("📮你寄信了没？", "寄信", "还没有。", "还没有"),
            ("📮你寄过信吗？", "寄", "我没有。", "没有"),
            ("📮你寄信了吗", "寄信", "没呢。", "没"),
            ("📮我没寄信。", "寄", "我也没。", "也没"),
            ("📮我没寄信。", "寄", "我也没有。", "也没有"),
            ("📮我没寄信。", "寄", "我也还没。", "也还没"),
        ):
            with self.subTest(question=question, answer=answer):
                turns = _turns(question, answer)
                result = decode_boundary(turns)
                source = [e["predicate"] for e in result["events"] if e["predicate"][0] == 0]
                start = question.index(verb) + 1
                self.assertEqual(source, [[0, start, start + len(verb)]])
                replies = [c for c in result["candidates"] if c["predicate"][0] == 1]
                offset = answer.index(word) + int(answer.startswith("🧵"))
                self.assertEqual([(c["predicate"], c["kind"]) for c in replies],
                                 [([1, offset, offset + len(word)], "ellipsis")])
                self.assertTrue({"negative_reply", "reply_only", "fusion:alternative",
                                 f"antecedent:0:{start}:{start + len(verb)}"} <= set(replies[0]["evidence"]))
                for key in ("events", "triples", "argument_candidates"):
                    self.assertFalse([item for item in result[key] if item["predicate"][0] == 1])

    def test_no_inheritance_without_a_matching_question_or_negative_source(self):
        for prior, reply in (
            ("我寄信了。", "还没有。"), ("我寄信了。", "我也没。"),
            ("谁寄了信？", "还没。"), ("你寄信了吗？", "我也没。"),
            ("你寄了信会旅行吗？", "还没。"), ("你没寄信吗？", "我也没。"),
            ("你吃了几块饼吗？", "还没有。"), ("你过得好吗？", "没有。"),
            ("你寄信了吗？今天几号？", "还没。"), ("你寄信了吗？换个话题。", "还没。"),
            ("她说你寄信了吗？", "我没有。"), ("如果我没寄信。", "我也没有。"),
            ("她说我没寄信。", "我也没有。"), ("我没寄信。", "也没有消息。"),
            ("你寄信了吗？", "还没寄。"), ("你寄信了吗？", "没呢，明天再寄。"),
            ("你寄信了吗？", "她说没有。"), ("你寄信了吗？", "还没吗？"),
        ):
            with self.subTest(prior=prior, reply=reply):
                rows = decode_boundary(_turns(prior, reply))["candidates"]
                self.assertFalse([c for c in rows if c["kind"] == "ellipsis"])
        same = [dict(speaker="A", text=t) for t in ("你寄信了吗？", "还没。")]
        self.assertFalse([r for r in decode_boundary(same)["candidates"] if r["kind"] == "ellipsis"])
        result = decode_boundary(_turns("你寄信了吗？", "还没寄。"))
        self.assertIn([1, 2, 3], [c["predicate"] for c in result["candidates"]])

    def test_a_new_sentence_or_correction_blocks_the_old_anchor(self):
        for prior in ("我寄了信。我相信她。", "我寄了信。不对。", "我寄了信，刚才说错了。"):
            with self.subTest(prior=prior):
                rows = decode_boundary(_turns(prior, "我也是。"))["candidates"]
                self.assertFalse([r for r in rows if "echo" in r["evidence"]])

    def test_final_sentence_can_offer_its_own_tentative_predicate(self):
        turns = _turns("📮我寄了信。🌿我相信她。", "我也是。")
        result = decode_boundary(turns)
        self.assertEqual(result["events"], decode_boundary(turns[:1])["events"])
        reply = result["candidates"][-1]
        self.assertEqual(reply["predicate"], [1, 1, 3])
        self.assertTrue({"reply_only", "antecedent:0:10:12"} <= set(reply["evidence"]))

    def test_denial_is_not_an_antecedent_for_a_new_assertion(self):
        turns = _turns("你寄信了吗？", "还没有。", "我也是。")
        result = decode_boundary(turns)
        self.assertEqual(result["events"], decode_boundary(turns[:1])["events"])
        self.assertEqual([c["predicate"] for c in result["candidates"] if c["kind"] == "ellipsis"],
                         [[1, 0, 3]])
        self.assertEqual(predicate_stages(turns, project(result), propose_boundary)[1, 0, 3], "reply_only")


class PublicReplyTests(TestCase):
    def test_direct_modal_answer_points_to_a_selected_predicate_in_its_question(self):
        for question, answer, source in (("你会修车吗？", "我会。", [0, 2, 3]),
                                         ("你能把门打开吗？", "可以。", [0, 4, 6])):
            with self.subTest(question=question):
                turns = _turns(question, answer)
                result = decode_boundary(turns)
                self.assertIn(source, [e["predicate"] for e in result["events"]])
                answers = [c for c in result["candidates"] if "modal_reply" in c["evidence"]]
                self.assertEqual(len(answers), 1)
                self.assertIn("antecedent:" + ":".join(map(str, source)), answers[0]["evidence"])
                self.assertIn("fusion:alternative", answers[0]["evidence"])
                self.assertFalse([e for e in result["events"] if e["predicate"][0] == 1])

    def test_a_modal_question_alone_cannot_supply_an_unrelated_predicate(self):
        for question in ("你能吗？", "我会修车，你能吗？", "我会修车。你能吗？"):
            with self.subTest(question=question):
                result = decode_boundary(_turns("我喜欢旅行。", question, "能。"))
                answers = [c for c in result["candidates"] if "modal_reply" in c["evidence"]]
                self.assertEqual(len(answers), 1)
                self.assertFalse([s for s in answers[0]["evidence"] if s.startswith("antecedent:")])

    def test_antecedents_are_real_prior_candidates_and_keep_existing_coverage(self):
        from s90_lanes.eval.api import score_all
        from s90_lanes.eval.dataset import read_rows

        # Published public counts for 6dc8cb3b43c7. Compare the integrated
        # route with the same search, using gold only after prediction.
        anchored = 0
        for split, coverage, selected, width in (("train", 438, 292, 1835), ("dev", 215, 128, 736)):
            rows = read_rows(split)
            decoded = [decode_boundary(row["turns"]) for row in rows]
            results = [project(output) for output in decoded]
            metrics = score_all(rows, results)
            offered = sum(len(output["candidates"]) for output in decoded)
            self.assertGreaterEqual(metrics["predicate_candidates_hit"], coverage)
            self.assertGreaterEqual(metrics["predicate_hit"], selected)
            self.assertLessEqual(offered, width)
            self.assertEqual(metrics["refused"], 0)
            for row, output in zip(rows, decoded, strict=True):
                candidates = {tuple(c["predicate"]) for c in output["candidates"]}
                selected_spans = {tuple(e["predicate"]) for e in output["events"]}
                gold = {tuple(e["predicate"]) for e in row["gold"]["events"] if e["implicit"]}
                for cue in output["candidates"]:
                    if "echo" not in cue["evidence"]:
                        continue
                    anchored += 1
                    span = tuple(cue["predicate"])
                    self.assertIn(span, gold)
                    sources = [item for item in cue["evidence"] if item.startswith("antecedent:")]
                    self.assertEqual(len(sources), 1)
                    source = tuple(map(int, sources[0].split(":")[1:]))
                    self.assertEqual(source[0] + 1, span[0])
                    self.assertIn(source, candidates & selected_spans)
        self.assertGreater(anchored, 0)
