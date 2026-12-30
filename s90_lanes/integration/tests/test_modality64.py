"""Open controls for the optional modal operator and the four-stage contract."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import CONTRAST_ROUTE, MODAL_ROUTE, decode_dialogue
from s90_integrated.schema import ContractError, validate_span
from s90_lanes.integration import api, shadow
from s90_lanes.joint import api as joint, modality
from .test_contrast61 import CONFIG, locate, rows
from .test_transfer58 import published

SCOPED = dict(CONFIG, modality="scoped")


class Operators(TestCase):
    def test_exact_ranges_and_counterfactuals_across_windows(self):
        for line, word, tags, cues in (
            ("我猜我可能买了车票。", "买", [["belief", "local"], ["modal", "local"]], ["猜", "可能"]),
            ("我梦见：我喝了咖啡。", "喝", [["imagined", "bridge"]], ["梦见"]),
            ("我喝了咖啡，这点我记不清了。", "喝", [["uncertain", "suffix"]], ["记不清"]),
            ("我险些喝了那杯茶。", "喝", [["near_miss", "local"]], ["险些"]),
            ("我可能买了票，确定后我又买了花。", "买", [], []),
            ("我以为他没来但我喝了茶。", "喝", [], []),
            ("我不确定他说了什么。", "不确定", [], []),
            ("我梦见他醒了。", "梦见", [], []),
            ("我不再假装了，我买了书。", "买", [], []),
            ("我毫不怀疑我买了票。", "买", [], []),
            ("我买了花，我记不清他来了几次。", "买", [], []),
            ("我可能说过“我买了票”。", "买", [], []),
            ("我排除了这种可能，随后我买了茶。", "买", [], []),
        ):
            text = "🍀" * 133 + line + "🌿" * 120
            with self.subTest(line=line):
                spans = [locate(text, c) for c in cues]
                result = modality.trace(rows(text), locate(text, word), "scoped")
                self.assertEqual(result, (tags, spans))
                for span in spans:
                    validate_span(span, rows(text))
        with self.assertRaises(ContractError):
            modality.trace(rows("🌿我猜我买了花"), [0, 1, 3], "scoped")

    def test_dangling_introduction_is_not_also_a_backward_credit(self):
        for text, before, after in (
            ("我喝了茶，我不确定，他有没有买票。", False, True),
            ("我喝了茶，这点我记不清了，我买了花。", True, False),
            ("我喝了茶，我不确定：他买过花吗？", False, True),
        ):
            with self.subTest(text=text):
                for verb, expected in (("喝", before), ("买", after)):
                    self.assertEqual(bool(modality.trace(rows(text), locate(text, verb), "scoped")[0]), expected)

    def test_partial_operator_never_supplies_experience(self):
        for text in ("我差点没赶上车。", "我差点没买到票。"):
            out = published(MODAL_ROUTE, rows(text))
            fragment = next(e for e in out["events"] if e["lemma"] == "差")
            self.assertFalse(fragment["memory_eligible"])
            self.assertNotEqual(fragment["factuality"], "asserted")
            self.assertEqual(fragment["attribution"]["evidence"]["modality"], [locate(text, "差点")])
            self.assertEqual(out["consumer_views"]["life"]["events"], [])

    def test_different_operators_and_provenance(self):
        for text, word, expected, cue in (
            ("🍵我猜我喝了茶。", "喝", "possible", "猜"),
            ("我买了花，这我不确定。", "买", "unknown", "不确定"),
            ("我梦见我买了车。", "买", "not_asserted", "梦见"),
            ("他说：“如果我可能买了花。”", "买", "not_asserted", "可能"),
        ):
            turns = rows(text)
            with self.subTest(text=text):
                old, new = [published(arm, turns) for arm in (CONTRAST_ROUTE, MODAL_ROUTE)]
                self.assertEqual(new["engine_version"], api.MODAL_VERSION)
                self.assertEqual(new["provenance"]["route"], MODAL_ROUTE)
                a, b = [next(e for e in out["events"] if e["predicate"] == locate(text, word))
                        for out in (old, new)]
                for name in ("source", "source_span", "negated", "quoted", "hypothetical", "confidence"):
                    self.assertEqual(a.get(name), b.get(name))
                self.assertEqual(b["factuality"], expected)
                self.assertFalse(b["memory_eligible"])
                self.assertTrue(all(arg["status"] != "asserted" for arg in b["arguments"]))
                views = shadow._host_coordinates(new["consumer_views"], (49,))
                frame = next(e for e in views["core"]["events"] if e["lemma"] == word)
                self.assertEqual(frame["attribution"]["evidence"]["modality"],
                                 [[49, *locate(text, cue)[1:]]])
                self.assertNotIn(frame, views["life"]["events"])
                self.assertIn(frame, views["attention"]["events"])

    def test_original_status_and_family_of_ablations(self):
        for text, verb, expected in (("我以为，昨天我买了花。", "买", [0, 1, 1]),
                                     ("我买了花，我记不清了。", "买", [0, 0, 1]),
                                     ("我可能买了书。", "买", [1, 1, 1])):
            self.assertEqual([len(modality.trace(rows(text), locate(text, verb), p)[0])
                              for p in modality.POLICIES], expected)
        out = published(MODAL_ROUTE, rows("我以为我买了花，其实我喝了茶。"))
        self.assertEqual([(e["lemma"], e["factuality"]) for e in out["events"]],
                         [("买", "possible"), ("喝", "asserted")])

    def test_negating_possibility_cannot_confirm_an_experience(self):
        for text in ("不可能是我喝了咖啡。", "没可能是我喝了咖啡。", "不应该是我喝了咖啡。",
                     "我喝了咖啡。这个我不确定。"):
            with self.subTest(text=text):
                out = published(MODAL_ROUTE, rows(text))
                target = next(e for e in out["events"] if e["lemma"] == "喝")
                self.assertNotEqual(target["factuality"], "asserted")
                self.assertFalse(target["memory_eligible"])
                self.assertFalse(out["consumer_views"]["life"]["events"])

    def test_untrusted_publication_fails_closed(self):
        original = joint.decode
        turns = rows("🍊我应该很失望。")
        for change in ("geometry", "missing", "kind", "grant", "event", "claim", "metadata", "extra"):
            def alter(*args, **kwargs):
                out = original(*args, **kwargs)
                event = next(e for e in out["events"] if e["lemma"] == "失望")
                evidence = event["attribution"]["evidence"]
                if change == "geometry":
                    evidence["modality"] = [[0, 2, 3]]
                elif change == "missing":
                    del evidence["modality"]
                elif change == "kind":
                    event["attribution"]["cues"]["modality"][0][0] = "belief"
                elif change == "grant":
                    event["memory_eligible"] = True
                elif change == "claim":
                    event["attribution"]["claim_factuality"] = "asserted"
                elif change == "event":
                    event["factuality"] = "asserted"
                elif change == "extra":
                    out["diagnostics"]["modality"]["extra"] = True
                else:
                    out["diagnostics"]["modality"]["affected"] = True
                return out
            with self.subTest(change=change), patch.object(joint, "decode", side_effect=alter):
                result = api.analyze_dialogue(turns, SCOPED)
                self.assertEqual(result["diagnostics"]["errors"]["joint"], "ContractError")
                self.assertEqual(result["diagnostics"]["modality"], {"status": "NOT_RUN"})
                self.assertFalse(result["consumer_views"]["life"]["events"])
                self.assertFalse(result["consumer_views"]["emotion"]["self_reports"])
                self.assertFalse(any(e["memory_eligible"] for e in result["events"]))

    def test_rollback_config_and_private_diagnostics(self):
        turns = rows("我以为我买了鲜花。")
        baseline = api.analyze_dialogue(turns)
        for opts in (dict(SCOPED, contrastive_negation=False), dict(SCOPED, modality=True),
                     dict(SCOPED, modality=None), dict(SCOPED, modality="scope")):
            out = api.analyze_dialogue(turns, opts)
            self.assertEqual(out["diagnostics"]["errors"]["config"], "invalid_modality")
            self.assertEqual(out["events"], baseline["events"])
        out = api.analyze_dialogue(turns, dict(SCOPED, mode="shadow"))
        self.assertEqual(out["consumer_views"], baseline["consumer_views"])
        summary = out["diagnostics"]["shadow"]
        self.assertEqual(summary["modality"]["affected"], 1)
        self.assertNotIn("鲜花", json.dumps(summary, ensure_ascii=False))
        self.assertEqual(decode_dialogue(turns, shadow_routes=[MODAL_ROUTE])["events"],
                         decode_dialogue(turns)["events"])
        with self.assertRaises(ContractError):
            joint.decode(turns, [], [], modality="scoped")

    def test_fifty_turn_isolation(self):
        turns = rows("我以为，") + rows("嗯。") * 48 + rows("我买了票。")
        original = deepcopy(turns)
        arms = [MODAL_ROUTE, CONTRAST_ROUTE]
        expected = {r: published(r, turns) for r in arms}
        self.assertNotIn("modality", expected[CONTRAST_ROUTE]["diagnostics"])
        self.assertEqual(expected[MODAL_ROUTE]["diagnostics"]["modality"]["affected"], 0)
        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(list(pool.map(lambda r: published(r, turns), arms * 2)),
                             [expected[r] for r in arms * 2])
        self.assertEqual(turns, original)
