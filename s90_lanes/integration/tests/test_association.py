"""Independent consumer boundary checks, using real candidate decoding unless injected."""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations
import json
from random import Random
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import association as assoc
from s90_lanes.integration import shadow


def row(key, text=None, **fields):
    value = dict(scope="local", id=key, speaker="A", version=1)
    if text is not None:
        value["text"] = text
    value.update(fields)
    return value


def compare(rows, **kw):
    return assoc.compare_association(rows, scope="local", self_speaker="A", **kw)


def chosen(rows, **kw):
    return assoc.bounded_association(rows, scope="local", self_speaker="A", **kw)["arms"]["bounded"]


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.old = row("old", "我买了咖啡。", allow_context=True)
        self.now = row("now", "我喝了咖啡。")

    def test_one_decode_unchanged_immutable_and_no_reference_calls_in_single_arm(self):
        items = [self.old, self.now]
        original = deepcopy(items)
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decoder:
            result = compare(items)
        decoder.assert_called_once()
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(items, original)
        with self.assertRaises(TypeError):
            result["arms"]["bounded"]["association"][0]["earlier"].append(4)
        with patch.object(assoc, "_recall", side_effect=AssertionError), \
                patch.object(shadow, "_materials", side_effect=AssertionError):
            single = chosen(items)
        self.assertEqual(result["arms"]["bounded"], single)
        self.assertEqual(single["sources"], [dict(id="old", speaker="A", version=1)])

    def test_grants_before_decoder_and_original_coordinates_after_filter(self):
        denied = row("x", "我看了电影。")
        peer = row("y", "我买了咖啡。", speaker="B", allow_context=True)
        rows = [denied, dict(self.old, text="🎈我买了咖啡。"), peer, self.now]
        with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decoder:
            out = compare(rows, budget_utf16=8)
        self.assertEqual([r["text"] for r in decoder.call_args.args[0]], [rows[1]["text"], rows[3]["text"]])
        for arm in out["arms"].values():
            self.assertTrue(all(item["turn"] == 1 for item in arm["context"]))
        best = out["arms"]["bounded"]
        self.assertEqual(best["used_utf16"], 8)
        self.assertEqual(best["association"], [dict(basis="same_theme_text", earlier=[1, 5, 7], now=[3, 3, 5])])
        self.assertFalse(chosen(rows, budget_utf16=7)["context"])
        self.assertFalse(chosen(rows, budget_utf16=0)["context"])

    def test_ungranted_root_blocks_grandchildren_and_dependent_focus(self):
        child = row("child", "我订了咖啡。", reply_to=["old", 1], allow_context=True)
        grand = row("grand", "我带了咖啡。", reply_to=["child", 1], allow_context=True)
        for root in [dict(self.old, speaker="B"), dict(self.old, allow_context=False)]:
            for focus in [self.now, dict(self.now, reply_to=["grand", 1])]:
                with patch.object(shadow, "analyze_dialogue", wraps=shadow.analyze_dialogue) as decoder:
                    out = compare([root, child, grand, focus])
                self.assertEqual(decoder.call_args.args[0], [dict(text=focus["text"], speaker="A")])
                self.assertEqual(out["authorized"], "reply_to" not in focus)
                self.assertFalse(any(a["context"] for a in out["arms"].values()))

    def test_edits_and_withdrawals_never_resurrect_old_branches(self):
        child = row("child", "我订了咖啡。", reply_to=["old", 1], allow_context=True)
        for update in (row("old", withdrawn=True, version=2),
                       dict(self.old, version=2, allow_context=False),
                       dict(self.old, text="我买了鲜花。", version=2)):
            out = compare([self.old, child, update, child, self.old, self.now])
            self.assertFalse(any(a["context"] for a in out["arms"].values()))
        replaced = dict(self.old, version=2, text="我买了鲜花。")
        rebound = dict(child, version=2, reply_to=["old", 2])
        self.assertEqual(chosen([self.old, child, replaced, rebound, self.now])["sources"],
                         [dict(speaker="A", id="child", version=2)])

    def test_history_distance_and_eviction_include_filtered_turns(self):
        old = dict(self.old, text="我用相机拍了照片。")
        now = dict(self.now, text="我用相机拍了风景。")
        hidden = [row(str(i), "嗯。") for i in range(49)]
        fit = chosen([old, *hidden[:7], now])["association"][0]
        self.assertEqual(fit["basis"], "same_method")
        self.assertEqual(fit["now_action"][0], 8)
        self.assertEqual(fit["earlier_action"][0], 0)
        self.assertFalse(chosen([old, *hidden[:8], now])["context"])
        child = dict(self.old, id="child", reply_to=["old", 1])
        self.assertFalse(chosen([self.old, child, *hidden[:48], self.now])["context"])
        self.assertTrue(chosen([self.old, *hidden[:48], self.now])["context"])

    def test_no_material_on_degradation_or_scope_and_protocol_mismatch(self):
        for bad in (dict(self.now, scope="else"), dict(self.now, version=True),
                    dict(self.old, version=2, speaker="B"), dict(self.old, allow_context=1),
                    dict(self.now, reply_to=["old", 2])):
            with patch.object(shadow, "analyze_dialogue") as decoder, self.assertRaises(ContractError):
                compare([self.old, bad])
            decoder.assert_not_called()
        for budget in (False, 4097, -1, 3.0):
            with self.assertRaises(ContractError):
                compare([self.old, self.now], budget_utf16=budget)
        with patch("s90_lanes.joint.api.decode", side_effect=RuntimeError):
            out = compare([self.old, self.now])
        self.assertFalse(out["healthy"])
        self.assertEqual(out["current"]["text"], self.now["text"])
        self.assertFalse(any(a["context"] for a in out["arms"].values()))

    def test_reject_whole_utterance_when_incomplete_or_mixed(self):
        for text in ("我买了咖啡；他没有", "我爸说我买了咖啡。", "我和她买了咖啡。",
                     "我买了咖啡。其实他买了饼干。", "我买了咖啡，应该吧。",
                     "我买了咖啡。我忘了说，是她买的。", "我本来想买咖啡。",
                     "我买了咖啡。未付款。", "我买了咖啡。她帮我拿的。"):
            with self.subTest(text=text):
                self.assertFalse(chosen([dict(self.old, text=text), self.now])["context"])
        self.assertFalse(chosen([self.old, dict(self.now, text="我喝了咖啡。店主呢。")])["context"])
        self.assertFalse(chosen([self.old, dict(self.now, text=" 我买了咖啡！\n")])["context"])

    def test_group_knapsack_matches_exhaustive_search(self):
        rng = Random(90)
        for _ in range(120):
            texts = [rng.choice("甲乙丙丁🎈") + "！" * rng.randrange(4) for _ in range(9)] + ["丁"]
            window = SimpleNamespace(active=[dict(text=t) for t in texts], budget=rng.randrange(13))
            hits = [(rng.choice((1, 2, 4)), i, {}) for i in range(len(texts) - 1)]
            best = assoc._pack(window, hits, optimize=True)
            self.assertLessEqual(len(best), 3)
            self.assertLessEqual(sum(item[3] for item in best), window.budget)
            keys = {texts[item[1]].strip("！") for item in best}
            self.assertNotIn("丁", keys)
            self.assertEqual(len(keys), len(best))
            expected = 0
            for n in (1, 2, 3):
                for selection in combinations(hits, n):
                    items = [texts[item[1]] for item in selection]
                    if len({"丁", *(s.strip("！") for s in items)}) != n + 1:
                        continue
                    if len("".join(items).encode("utf-16-le")) <= 2 * window.budget:
                        expected = max(expected, sum(item[0] for item in selection))
            self.assertEqual(sum(item[0] for item in best), expected)


if __name__ == "__main__":
    unittest.main()
