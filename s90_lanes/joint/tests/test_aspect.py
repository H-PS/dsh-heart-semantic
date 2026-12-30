from unittest import TestCase

from s90_integrated.schema import ContractError, utf16_length, validate_span
from s90_lanes.crossturn.api import resolve
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint.api import _factuality, decode
from s90_lanes.joint.aspect import apply_aspect
from scripts import research_intent7


def locate(text, word, *, last=False):
    start = text.rindex(word) if last else text.index(word)
    offset = utf16_length(text[:start])
    return [0, offset, offset + utf16_length(word)]


class AspectTests(TestCase):
    def reading(self, text, word, *, last=False):
        turns = [dict(speaker="user", text=text)]
        predicate = locate(text, word, last=last)
        claim = _factuality(turns, predicate, None)
        rejected = apply_aspect(turns, predicate, claim)
        self.assertEqual(rejected, claim["reason"] == "adverbial_context")
        if claim["factuality"] != "asserted":
            self.assertFalse(claim["memory_eligible"])
        for span in claim["scope"]["evidence"].get("aspect", []):
            validate_span(span, turns)
        return claim

    def test_prospective_perfective_and_quoted_contrasts(self):
        for text, word, expected in (
            ("那我替你缝纽扣。", "缝", "possible"),
            ("那我替你缝了纽扣。", "缝", "asserted"),
            ("我昨天替你缝纽扣。", "缝", "asserted"),
            ("我想买了票再上车。", "买", "possible"),
            ("我不想买票。", "买", "not_asserted"),
            ("我刚才还了书。", "还", "asserted"),
            ("我等了三分钟。", "等", "asserted"),
            ("我等会议结束。", "等", "asserted"),
            ("你帮忙收衣服。", "收", "not_asserted"),
            ("那我帮你取书吗？", "取", "unknown"),
            ("她说：“我先收衣服。”", "收", "unknown"),
        ):
            with self.subTest(text):
                self.assertEqual(self.reading(text, word)["factuality"], expected)

    def test_local_evidence_beyond_context_window(self):
        text = "🍐" * 160 + "我刚取了梨，但是🪴我等会儿取花。"
        claim = self.reading(text, "取", last=True)
        self.assertEqual(claim["scope"]["evidence"]["aspect"], [locate(text, "等会儿")])
        self.assertEqual(self.reading(text, "取")["factuality"], "asserted")
        with self.assertRaises(ContractError):
            apply_aspect([dict(text=text)], [0, 1, 2], {})

    def test_modifier_not_the_action(self):
        text = "我还没还画册。"
        self.assertEqual(self.reading(text, "还")["reason"], "adverbial_context")
        self.assertEqual(self.reading(text, "还", last=True)["reason"], "negation")
        self.assertEqual(self.reading("你还没还画册？", "还", last=True)["reason"], "question")
        self.assertEqual(self.reading("我还没还书。你呢？", "还", last=True)["reason"], "negation")
        self.assertEqual(self.reading("借没借书？", "借", last=True)["reason"], "question")
        self.assertEqual(self.reading("等会儿我去取花。", "等")["reason"], "adverbial_context")

    def test_research_projection_preserves_closed_gates(self):
        research_intent7.checks()
        weights, stats = research_intent7.learn([])
        self.assertIsNone(weights)
        self.assertEqual(stats["status"], "NOT_RUN")

    def test_only_tracked_decoding_filters_modifier_and_retains_proposal(self):
        text = "🧵我等会儿缝纽扣。"
        turns = [dict(speaker="user", text=text)]
        spans = [locate(text, word) for word in ("等", "缝")]
        candidates = [dict(span=span, kind="explicit", score=.96) for span in spans]
        context = resolve(turns, [dict(predicate=span, status="candidate") for span in spans])
        self.assertEqual([event["predicate"] for event in context["events"]], spans[1:])
        self.assertEqual(len(decode(turns, candidates, [])["events"]), 2)
        tracked = decode(turns, candidates, [], context_info=context)
        self.assertEqual(len(tracked["candidates"]), 2)
        self.assertEqual([event["predicate"] for event in tracked["events"]], spans[1:])
        self.assertEqual(tracked["events"][0]["factuality"], "possible")
        rejected, = tracked["diagnostics"]["rejected_predicates"]
        self.assertEqual(rejected["evidence"], [locate(text, "等会儿")])

    def test_candidate_life_and_attention_on_same_action(self):
        for text, completed in (("那我替你寄明信片。", False), ("我已经替你寄了明信片。", True)):
            result = analyze_dialogue([dict(text=text, speaker="user")],
                                      dict(mode="candidate", self_speaker="user"))
            self.assertFalse(result["diagnostics"]["errors"])
            views = result["consumer_views"]
            event, = [event for event in views["core"]["events"] if event["predicate"] == locate(text, "寄")]
            self.assertEqual(event["memory_eligible"], completed)
            self.assertEqual(event in views["life"]["events"], completed)
            if not completed:
                self.assertIn(event, views["attention"]["events"])
                self.assertEqual(event["attribution"]["claim_factuality"], "possible")
