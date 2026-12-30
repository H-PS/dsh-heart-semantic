"""Local attribution regressions. These authored contrasts are development data."""
from __future__ import annotations

from unittest import TestCase

from s90_integrated.schema import validate_span
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint.api import decode
from s90_lanes.joint.scope import proposition_scope, report_details
from s90_lanes.joint.tests.test_aspect import locate


# Target the final occurrence. A missing source is an explicit abstention.
PROBES = (
    ("同事的原话是：我喜欢木雕。", "喜欢", "原话", "同事"),
    ("🍐小乔的原文如下：我寄了信。", "寄", "原文", "小乔"),
    ("群主留言：我喜欢围棋。", "喜欢", "留言", "群主"),
    ("阿明发来的留言内容是 : 我买了花。", "买", "留言内容", "阿明"),
    ("他的回信里写着：我上周搬家了。", "搬家", "回信", "他"),
    ("这是她的原话：我昨天去了。", "去", "原话", "她"),
    ("原话是：我看过这个展。", "看", "原话", None),
    ("有人留言：我已经借到了。", "借", "留言", None),
    ("她的原话是：我已经到站，我寄了行李。", "寄", "原话", "她"),
    ("阿亮回答：刚到家，我喜欢木雕。", "喜欢", "回答", "阿亮"),
    ("他告诉我: 车来了，路通了，我赶上车了。", "赶上", "告诉我", "他"),
    ("她说：我喜欢茶，我喜欢咖啡。", "喜欢", "说", "她"),
    ("老张的原话是：如果我没去，就先取消。", "取消", "原话", "老张"),
    ("小乔的原话是：小陈留言：我去过。", "去", "留言", "小陈"),
    ("同事的原话是：“我喜欢木雕。”", "喜欢", "原话", "同事"),
    ("我喜欢木雕。", "喜欢", None, None),
    ("今天的收获：我喜欢木雕。", "喜欢", None, None),
    ("好消息：我买到了票。", "买", None, None),
    ("我的感受是：我喜欢旅行。", "喜欢", None, None),
    ("我说实话：我喜欢这张画。", "喜欢", None, None),
    ("我12:30到了。", "到", None, None),
    ("我读了他的原文，我喜欢木雕。", "喜欢", None, None),
    ("原话是我写的，我喜欢木雕。", "喜欢", None, None),
    ("他说\n我喜欢木雕。", "喜欢", None, None),
    ("她说：我喜欢画；我喜欢茶。", "喜欢", None, None),
    ("她的原话是：我昨天搬家了。我买了菜。", "买", None, None),
    ("她留言：我先走了，不过我买了礼物。", "买", None, None),
    ("阿亮回答：我喜欢纸雕，至于我，我喜欢木雕。", "喜欢", None, None),
    ("他写道：我喜欢唱歌，我倒是喜欢画画。", "喜欢", None, None),
    ("小乔的原话是：“我喜欢木雕。”我喜欢陶器。", "喜欢", None, None),
)


class AttributionTests(TestCase):
    def test_report_and_source_are_independent(self):
        for text, target, cue, name in PROBES:
            with self.subTest(text=text, target=target):
                turns = [dict(speaker="A", text=text)]
                scope = proposition_scope(turns, locate(text, target, last=True))
                evidence = scope["evidence"]["quoted"]
                for span in evidence:
                    validate_span(span, turns)
                direct, words, source = report_details(turns, evidence)
                self.assertEqual(scope["quoted"], cue is not None)
                self.assertEqual(direct, bool(cue and "“" in text))
                self.assertEqual(words, [cue] if cue else [])
                self.assertEqual(source, locate(text, name) if name else None)
                if cue:
                    self.assertIn(locate(text, cue), evidence)

    def test_source_and_local_operators_compose_with_utf16_clipping(self):
        text = "🍒" * 150 + "阿青的原话是：如果没下雨，我就不带伞。"
        turns = [dict(speaker="A", text=text)]
        predicate = locate(text, "带")
        event, = decode(turns, [dict(span=predicate, score=.96)], [], context_info={"events": []})["events"]
        self.assertEqual(event["source_span"], locate(text, "阿青"))
        self.assertEqual(event["attribution"]["evidence"], {
            "quoted": [locate(text, "原话")], "negated": [locate(text, "不")],
            "hypothetical": [locate(text, "如果")],
        })
        self.assertEqual(event["attribution"]["claim_source"], "reported_other")
        self.assertTrue(event["quoted"] and event["negated"] and event["hypothetical"])
        self.assertFalse(event["memory_eligible"])

    def test_candidate_route_separates_report_from_self(self):
        for text, reported in (("同事的原话是：我喜欢木雕。", True),
                               ("群主留言：我喜欢木雕。", True),
                               ("同事的原话是：我喜欢纸雕。我喜欢木雕。", False),
                               ("我的感受是：我喜欢木雕。", False)):
            with self.subTest(text=text):
                result = analyze_dialogue([dict(speaker="A", text=text)], dict(mode="candidate", self_speaker="A"))
                self.assertEqual(result["diagnostics"]["selected"], "candidate")
                self.assertFalse(result["diagnostics"]["errors"])
                views = result["consumer_views"]
                target = locate(text, "喜欢", last=True)
                event, = [e for e in views["core"]["events"] if e["predicate"] == target]
                self.assertEqual(event["quoted"], reported)
                self.assertEqual(event["source"], "reported" if reported else "speaker")
                self.assertEqual(event["factuality"], "not_asserted" if reported else "asserted")
                self.assertEqual(event["memory_eligible"], not reported)
                self.assertEqual(event in views["life"]["events"], not reported)
                if reported:
                    self.assertTrue(event["unresolved"])
                    self.assertIn(event, views["attention"]["events"])
