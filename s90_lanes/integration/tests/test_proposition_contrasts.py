"""Independent synthetic probes for source attribution at a designated action.

Only the transcript enters each predictor. One target per transcript is
adjudicated here. Other decoded events still count in the preservation checks.
None denotes live speech, True an anonymous report, a pair a named source.
"""
from collections import Counter
from functools import partial
from unittest import TestCase

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import validate_span
from s90_lanes.eval.worker import resolve
from .test_proposition import dialogue, locate

CASES = (
    (("我写了日记。",), 0, "写", None),
    (("老杜没寄包裹。",), 0, "寄", None),
    (("听说她卖了旧车，但我写了便条。",), 0, "写", None),
    (("她说我没去，可是我寄了快递。",), 0, "寄", None),
    (("老杜说：“我送了点心。”后来我借了雨衣。",), 0, "借", None),
    (("小说放在桌上，我卖了旧书。",), 0, "卖", None),
    (("如果我没写请假条，提醒我。",), 0, "写", None),
    (("我明天打算寄围巾。",), 0, "寄", None),
    (("我问你，我能借雨衣吗？",), 0, "借", None),
    (("她没说：", "我写了便条。"), 1, "写", None),
    (("我寄了雨衣。", "上句是老陈说的吗？"), 0, "寄", None),
    (("我寄了雨衣。", "送雨衣那句话是阿琴的原话。"), 0, "寄", None),
    (("我写了便条。", "我卖了旧车。", "上一句是阿琴的原话。"), 0, "写", None),
    (("老陈的短信：", "我卖了旧车。", "我送了围巾。"), 2, "送", None),
    (("阿琴说：“我写了便条。", "我送了围巾。”我借了雨衣。"), 1, "借", None),
    (("我喝了豆浆。", "他说：“刚才那句是老杜写的。”"), 0, "喝", None),
    (("老杜说我写了日记。",), 0, "写", (0, "老杜")),
    (("🦋阿琴说：“我没寄包裹。”",), 0, "寄", (0, "阿琴")),
    (("她告诉我他卖了旧车。",), 0, "卖", (0, "她")),
    (("“我送了点心。”老杜说。",), 0, "送", (0, "老杜")),
    (("听说他没写便条。",), 0, "写", True),
    (("「明早我借雨衣。」",), 0, "借", True),
    (("阿琴说：“老杜说『我写了收据。』”",), 0, "写", (0, "老杜")),
    (("老杜的短信：我没卖旧车。",), 0, "卖", (0, "老杜")),
    (("阿琴写道：", "明早我寄围巾。"), 1, "寄", (0, "阿琴")),
    (("老陈的短信：", "我卖了旧车。"), 1, "卖", (0, "老陈")),
    (("老杜说：“我送了围巾。", "我没借雨衣。”"), 1, "借", (0, "老杜")),
    (("我写了便条。", "上一句是阿琴的原话。"), 0, "写", (1, "阿琴")),
    (("我卖了旧车。", "刚才那句话是老陈讲的。"), 0, "卖", (1, "老陈")),
    (("我寄了雨衣。", "我借了雨衣。", "寄雨衣那句是老陈写的。"), 0, "寄", (2, "老陈")),
    (("周一我寄了围巾。", "周三我寄了围巾。", "周一寄围巾那句是阿琴说的。"), 0, "寄", (2, "阿琴")),
    (("同事转发给我：", "我吃了面包。"), 1, "吃", True),
)

PREDICTOR = resolve("s90_lanes.integration.proposition:decode", None)
ARMS = (partial(decode_dialogue, route="external_b"), partial(PREDICTOR, cross_turn=False), PREDICTOR)


def observations(predict):
    counts = Counter()
    for lines, t, word, owner in CASES:
        turns = dialogue(*lines)
        out = predict(turns)
        target = locate(turns, word, t)
        matches = [e for e in out["events"] if e["predicate"] == target]
        expected = owner is not None
        if not matches:
            counts["missing_predicate"] += 1
        found = matches[0] if matches else {}
        reported = found.get("quoted", found.get("source") == "reported")
        counts["false_credit"] += int(reported and not expected)
        counts["missed_credit"] += int(expected and not reported)
        counts["events"] += len(out["events"])
        counts["empty"] += int(not out["events"])
        span = found.get("source_span")
        if isinstance(owner, tuple):
            counts["named"] += 1
            counts["exact"] += int(span == locate(turns, owner[1], owner[0]))
        elif span:
            counts["spurious_owner"] += 1
    return counts


class AttributionContrasts(TestCase):
    def test_full_decoding_with_and_without_cross_turn_links(self):
        base, local, full = map(observations, ARMS)
        combined = observations(resolve("s90_lanes.integration:predict", None))
        self.assertEqual(combined, full)
        self.assertGreater(base["events"], 0)
        self.assertEqual(full["events"], base["events"])
        self.assertEqual(full["empty"], base["empty"])
        self.assertEqual(full["missing_predicate"], base["missing_predicate"])
        self.assertLess(full["false_credit"], base["false_credit"])
        self.assertLess(full["missed_credit"], local["missed_credit"])
        self.assertLess(full["missed_credit"], base["missed_credit"])
        self.assertGreater(full["exact"], local["exact"])
        self.assertEqual(full["spurious_owner"], 0)

    def test_exact_original_geometry_and_preserved_role_edges(self):
        for lines, *_ in CASES:
            turns = dialogue(*lines)
            base, local, full = (predict(turns) for predict in ARMS)
            for out in (local, full):
                self.assertEqual(out["triples"], base["triples"])
                self.assertEqual([e["predicate"] for e in out["events"]],
                                 [e["predicate"] for e in base["events"]])
                for event in out["events"]:
                    s = event["support"]
                    self.assertEqual(s["target"], event["predicate"])
                    if s["subject"]["span"]:
                        validate_span(s["subject"]["span"], turns)
                    for spans in s["evidence"].values():
                        for span in spans:
                            validate_span(span, turns)
                    for src in s["sources"] + s["alternatives"]:
                        for key in ("cue", "span", "opening", "closing", "content"):
                            if src.get(key):
                                validate_span(src[key], turns)
                        for key in ("condition", "negation", "uncertainty"):
                            for span in src[key]:
                                validate_span(span, turns)
                        if "target" in src:
                            original, mention = (validate_span(src["target"][k], turns)
                                                 for k in ("original", "mention"))
                            self.assertIn(original, [a["span"] for a in event["arguments"]])
                            self.assertLess(original[0], mention[0])
                            self.assertEqual(*(lines[t].encode("utf-16-le")[a*2:b*2]
                                               for t, a, b in (original, mention)))
