"""Development controls for optional local polarity and its read-only projection."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import CONTRAST_ROUTE, decode_dialogue
from s90_integrated.schema import ContractError, utf16_length, validate_span
from s90_lanes.integration import api, shadow
from s90_lanes.joint import api as joint, contrast
from s90_lanes.joint.scope import proposition_scope
from .test_transfer58 import CFG, PLACE, published


CONFIG = dict(CFG, contrastive_negation=True)


def rows(text):
    return [dict(speaker="user", text=text)]


def locate(text, word):
    start = utf16_length(text[:text.rindex(word)])
    return [0, start, start + utf16_length(word)]


class ContrastTests(TestCase):
    def test_target_and_cue_offsets_in_clipped_utf16(self):
        for line, verb, kind, cues in (
                ("并非昨天我买的蛋糕。", "买", "focus", ["并非"]),
                ("并不是我在车站买的书。", "买", "focus", ["并不是"]),
                ("不是我替她们买的零食。", "买", "focus", ["不是"]),
                ("我否认过我写了信。", "写", "denial", ["否认"]),
                ("并非我们没有买过花。", "买", "nested", ["并非", "没有"]),
                ("我买了生日蛋糕才怪。", "买", "reversal", ["才怪"]),
                ("我买了奶茶，这话不对。", "买", "reversal", ["这话不对"]),
                ("他没否认我买了花。", "买", "qualified", [])):
            text = "🛶" * 120 + line
            with self.subTest(line=line):
                turns = rows(text)
                scope = proposition_scope(turns, locate(text, verb), contrast_targets={})
                self.assertEqual(scope["contrast"], kind)
                self.assertEqual(scope["evidence"]["negated"], [locate(text, cue) for cue in cues])
                self.assertEqual(scope["negated"], len(cues) == 1)
                for spans in scope["evidence"].values():
                    for span in spans:
                        validate_span(span, turns)

    def test_competing_predicate_or_boundary_not_an_alternative(self):
        text = "🍁我喝了茶舒服才怪。"
        for evidence, expected in (([], False), (["fusion:alternative"], True)):
            index = contrast.targets([dict(evidence=evidence, span=locate(text, "舒服"))])
            self.assertIs(proposition_scope(rows(text), locate(text, "喝"), contrast_targets=index)["negated"],
                          expected)
        for text in ("不是只有我买了花。", "我买了药马上见效才怪。", "我买了花才怪他迟到。",
                     "我没否认。后来我买了花。", "不是他而是我买了花。"):
            self.assertNotIn("contrast", proposition_scope(rows(text), locate(text, "买"), contrast_targets={}))
        out = published(CONTRAST_ROUTE, rows("我买了咖啡会开心才怪。"))
        self.assertEqual([(e["lemma"], e["negated"]) for e in out["events"]], [("买", False), ("开心", True)])

    def test_cancelled_denial_is_neither_an_assertion_nor_a_negative(self):
        text = "🍀我没有否认我买过冰茶。"
        turns = rows(text)
        out = published(CONTRAST_ROUTE, turns)
        self.assertEqual(out["provenance"]["artifact"], api.CONTRAST_VERSION)
        self.assertEqual(out["provenance"]["route"], CONTRAST_ROUTE)
        event = next(e for e in out["events"] if e["predicate"] == locate(text, "买"))
        self.assertEqual(event["factuality"], "unknown")
        self.assertTrue(event["unresolved"])
        self.assertFalse(event["negated"] or event["memory_eligible"])
        self.assertEqual(event["attribution"]["evidence"]["qualification"], [[0, 3, 5], [0, 5, 7]])
        views = shadow._host_coordinates(out["consumer_views"], (49,))
        self.assertFalse(views["life"]["events"])
        self.assertEqual(next(e for e in views["core"]["events"] if e["lemma"] == "买")
                         ["attribution"]["evidence"]["qualification"], [[49, 3, 5], [49, 5, 7]])

    def test_source_and_condition_are_independent(self):
        text = "她说：“如果不是我买的书，就算了。”"
        out = published(CONTRAST_ROUTE, rows(text))
        event = next(e for e in out["events"] if e["predicate"] == locate(text, "买"))
        self.assertTrue(event["quoted"] and event["hypothetical"] and event["negated"])
        self.assertEqual(event["factuality"], "not_asserted")
        self.assertEqual(event["source"], "reported")
        self.assertFalse(event["memory_eligible"])

    def test_no_downgrade_or_grant_on_bad_publication(self):
        original = joint.decode
        turns = rows("我没否认我买了花。")
        for change in ("evidence", "count", "polarity", "memory", "claim", "extra"):
            def corrupt(*args, **kwargs):
                out = original(*args, **kwargs)
                event = out["events"][0]
                info = out["diagnostics"]["contrastive_negation"]
                if change == "evidence":
                    event["attribution"]["evidence"]["qualification"][0] = [0, 0, 1]
                elif change == "count":
                    info["qualified"] = True
                elif change == "polarity":
                    event["negated"] = True
                elif change == "claim":
                    event["attribution"]["claim_factuality"] = "asserted"
                elif change == "extra":
                    info["text"] = "unexpected"
                else:
                    event["memory_eligible"] = True
                return out
            with self.subTest(change=change), patch.object(joint, "decode", side_effect=corrupt):
                out = api.analyze_dialogue(turns, CONFIG)
                self.assertEqual(out["diagnostics"]["errors"]["joint"], "ContractError")
                self.assertEqual(out["diagnostics"]["contrastive_negation"], {"status": "NOT_RUN"})
                self.assertFalse(out["consumer_views"]["life"]["events"])
                self.assertFalse(any(e["memory_eligible"] for e in out["events"]))

    def test_isolated_shadow_and_fail_closed_config(self):
        turns = rows("不是我买的咖啡。")
        baseline = api.analyze_dialogue(turns)
        for opts in (dict(CONFIG, history_transfer="guard"), dict(CONFIG, contrastive_negation=1),
                     dict(mode="candidate", contrastive_negation=True)):
            out = api.analyze_dialogue(turns, opts)
            self.assertEqual(out["diagnostics"]["errors"]["config"], "invalid_contrastive_negation")
            self.assertEqual(out["events"], baseline["events"])
        with self.assertRaises(ContractError):
            joint.decode(turns, [], [], contrastive_negation=True)
        out = api.analyze_dialogue(turns, dict(CONFIG, mode="shadow"))
        self.assertEqual(out["consumer_views"], baseline["consumer_views"])
        report = out["diagnostics"]["shadow"]
        self.assertEqual(report["contrastive_negation"]["focus"], 1)
        self.assertNotIn("咖啡", json.dumps(report, ensure_ascii=False))
        self.assertEqual(decode_dialogue(turns, shadow_routes=[CONTRAST_ROUTE])["events"],
                         decode_dialogue(turns)["events"])

    def test_interleaved_routes_and_fifty_turns(self):
        turns = rows("嗯。") * 49 + rows("我买了咖啡才怪。")
        before = deepcopy(turns)
        arms = [PLACE, CONTRAST_ROUTE]
        expected = {r: published(r, turns) for r in arms}
        self.assertNotIn("contrastive_negation", expected[PLACE]["diagnostics"])
        self.assertEqual(expected[CONTRAST_ROUTE]["diagnostics"]["contrastive_negation"]["reversal"], 1)
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(list(pool.map(lambda r: published(r, turns), arms * 2)),
                             [expected[r] for r in arms * 2])
        self.assertEqual(turns, before)
