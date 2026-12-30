from __future__ import annotations

import copy
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "link87"), str(HERE)]

import core  # noqa: E402
import mentions  # noqa: E402

CORE_FIELDS = {
    "span", "from_base", "role_actor", "role_theme", "base_conf", "base_source",
    "score", "kinds", "source_score", "clause_initial", "is_history",
    "is_current", "is_pronoun_proposal",
}


def find_span(text: str, needle: str, occurrence: int = 0) -> list[int]:
    positions = []
    start = 0
    while True:
        pos = text.find(needle, start)
        if pos < 0:
            break
        positions.append(pos)
        start = pos + len(needle)
    pos = positions[occurrence]
    off = core.u16_offsets(text)
    return [off[pos], off[pos + len(needle)]]


def make(turns, pred_text="提供", pred_occ=0, role="actor", base_rows=None):
    turn = 1 if len(turns) > 1 else 0
    text = turns[turn]["text"]
    a, b = find_span(text, pred_text, pred_occ)
    pred = [turn, a, b]
    base_rows = [] if base_rows is None else base_rows
    items = core.build_slot_candidates(turns, base_rows, pred, role)
    return pred, base_rows, items


class MentionAugmentTests(unittest.TestCase):
    def assert_new_candidate_schema(self, turns, base, result, pred_turn, role):
        self.assertGreaterEqual(len(result), len(base))
        self.assertLessEqual(len(result) - len(base), 32)
        self.assertEqual(result[:len(base)], base)
        base_spans = {tuple(it["cand"]["span"]) for it in base}
        new_spans = set()
        ctx = base[0]["ctx"] if base else None
        for item in result[len(base):]:
            self.assertEqual(set(item), {"cand", "ctx"})
            if ctx is not None:
                self.assertIs(item["ctx"], ctx)
            cand = item["cand"]
            self.assertTrue(CORE_FIELDS.issubset(cand))
            for key, value in cand.items():
                if key in CORE_FIELDS:
                    continue
                self.assertTrue(key.startswith("m88_"), key)
                self.assertIsInstance(value, (int, float), key)
                self.assertNotIsInstance(value, bool, key)
                self.assertTrue(math.isfinite(float(value)), key)
            span = cand["span"]
            self.assertTrue(core.valid_span(turns, span))
            self.assertLess(span[0], pred_turn)
            tup = tuple(span)
            self.assertNotIn(tup, base_spans)
            self.assertNotIn(tup, new_spans)
            new_spans.add(tup)
            self.assertEqual(cand["is_history"], 1.0)
            self.assertEqual(cand["is_current"], 0.0)
            self.assertTrue(cand["kinds"])
            self.assertTrue(all(isinstance(k, str) and not k.startswith("m88_") for k in cand["kinds"]))
            self.assertTrue(core.surface(turns, span).strip())

    def test_01_preserves_existing_order_objects_and_features(self):
        turns = [
            {"speaker": "B", "text": "为您推荐星港国际大酒店(浦东机场二号航站楼店)，这里服务不错。"},
            {"speaker": "A", "text": "这家酒店提供早餐吗？"},
        ]
        pred, base_rows, base = make(turns)
        self.assertTrue(base)
        before_items = copy.deepcopy(base)
        before_features = [core.featurize_link(it) for it in base]
        result = mentions.augment(turns, base_rows, pred, "actor", base)
        self.assertEqual(base, before_items)
        self.assertEqual([core.featurize_link(it) for it in result[:len(base)]], before_features)
        self.assert_new_candidate_schema(turns, base, result, pred[0], "actor")

    def test_02_recovers_long_entity_with_parentheses_and_alias(self):
        turns = [
            {"speaker": "B", "text": "为您推荐星港国际大酒店(浦东机场二号航站楼店)，这里服务不错。"},
            {"speaker": "A", "text": "这家酒店提供早餐吗？"},
        ]
        pred, base_rows, base = make(turns)
        entity = "星港国际大酒店(浦东机场二号航站楼店)"
        gold = [0, *find_span(turns[0]["text"], entity)]
        base_spans = {tuple(it["cand"]["span"]) for it in base}
        self.assertNotIn(tuple(gold), base_spans)
        result = mentions.augment(turns, base_rows, pred, "actor", base)
        self.assertIn(tuple(gold), {tuple(it["cand"]["span"]) for it in result})
        self.assert_new_candidate_schema(turns, base, result, pred[0], "actor")

    def test_03_recovers_historical_object_after_trigger(self):
        turns = [
            {"speaker": "A", "text": "请问哪家餐厅有黑松露和牛蛋炒饭？"},
            {"speaker": "B", "text": "我想吃这个东西。"},
        ]
        pred, base_rows, base = make(turns, pred_text="吃", role="theme")
        dish = "黑松露和牛蛋炒饭"
        gold = [0, *find_span(turns[0]["text"], dish)]
        result = mentions.augment(turns, base_rows, pred, "theme", base)
        self.assertIn(tuple(gold), {tuple(it["cand"]["span"]) for it in result})
        self.assert_new_candidate_schema(turns, base, result, pred[0], "theme")

    def test_04_recovers_omitted_subject_person_identity(self):
        turns = [
            {"speaker": "A", "text": "来自成都的周明远研究员负责北区仓库盘点。"},
            {"speaker": "B", "text": "已经完成北区仓库盘点了吗？"},
        ]
        pred, base_rows, base = make(turns, pred_text="完成", role="actor")
        person = "周明远研究员"
        gold = [0, *find_span(turns[0]["text"], person)]
        result = mentions.augment(turns, base_rows, pred, "actor", base)
        self.assertIn(tuple(gold), {tuple(it["cand"]["span"]) for it in result})
        self.assert_new_candidate_schema(turns, base, result, pred[0], "actor")

    def test_05_causal_outputs_ignore_future_text_and_future_base_rows(self):
        prefix = [
            {"speaker": "A", "text": "来自成都的周明远研究员负责北区仓库盘点。"},
            {"speaker": "B", "text": "这家仓库提供冷藏服务吗？"},
        ]
        pred = [1, *find_span(prefix[1]["text"], "提供")]
        base = core.build_slot_candidates(prefix, [], pred, "actor")
        out_prefix = mentions.augment(prefix, [], pred, "actor", base)
        extended = prefix + [
            {"speaker": "A", "text": "湾流未来酒店(不存在店)提供全新服务。"},
            {"speaker": "B", "text": "湾流未来酒店(不存在店)怎么样？"},
        ]
        future_rows = [
            {"predicate": [2, *find_span(extended[2]["text"], "提供")], "role": "actor",
             "span": [2, *find_span(extended[2]["text"], "湾流未来酒店(不存在店)")], "confidence": 0.9}
        ]
        base2 = core.build_slot_candidates(extended, future_rows, pred, "actor")
        out_full = mentions.augment(extended, future_rows, pred, "actor", base2)
        self.assertEqual([it["cand"] for it in out_prefix[len(base):]],
                         [it["cand"] for it in out_full[len(base2):]])
        self.assertEqual([it["cand"] for it in out_prefix[:len(base)]],
                         [it["cand"] for it in out_full[:len(base2)]])
        for item in out_full:
            self.assertLessEqual(item["cand"]["span"][0], pred[0])
            self.assertNotIn("湾流未来酒店", core.surface(extended, item["cand"]["span"]))

    def test_06_budget_determinism_and_invalid_arguments(self):
        turns = [
            {"speaker": "B", "text": "为您推荐云海国际大酒店(东区航站楼店)，还有山景餐厅(西区店)，位于湖滨公园，也可以去湖心亭看看，附近有青禾面馆(老街口店)和松风茶馆(南门店)。"},
            {"speaker": "A", "text": "请问这里推荐哪些地方和餐厅？"},
        ]
        pred, base_rows, base = make(turns, pred_text="推荐", role="theme")
        first = mentions.augment(turns, base_rows, pred, "theme", base)
        second = mentions.augment(turns, base_rows, pred, "theme", base)
        self.assertEqual(first, second)
        self.assert_new_candidate_schema(turns, base, first, pred[0], "theme")
        self.assertEqual(mentions.augment(turns, [], [9, 0, 1], "actor", base), base)
        self.assertEqual(mentions.augment(turns, [], pred, "bad-role", base), base)
        empty_aug = mentions.augment(turns, [], pred, "actor", [])
        self.assertGreater(len(empty_aug), 0)
        self.assertLessEqual(len(empty_aug), 32)
        for item in empty_aug:
            self.assertEqual(set(item), {"cand", "ctx"})
            self.assertTrue(core.featurize_link(item))

    def test_07_training_fold_new23_historical_role_coverage_and_budget(self):
        inp = ROOT / "tmp/split/input.jsonl"
        gold_path = ROOT / "tmp/split/gold.jsonl"
        inputs = [json.loads(x) for x in inp.read_text(encoding="utf-8").splitlines()]
        golds = [json.loads(x) for x in gold_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(inputs), 357)
        self.assertEqual(len(golds), 357)
        total = covered_masked_before = covered_masked_after = 0
        covered_empty_before = covered_empty_after = causal_ok = 0
        for ri in range(334, 357):
            turns = inputs[ri]["turns"]
            gold = [dict(t) for t in golds[ri]["triples"]]
            for triple in gold:
                pred, role, span = triple["predicate"], triple["role"], triple["span"]
                if span[0] >= pred[0]:
                    continue
                total += 1
                empty_base = core.build_slot_candidates(turns, [], pred, role)
                if any(tuple(it["cand"]["span"]) == tuple(span) for it in empty_base):
                    covered_empty_before += 1
                empty_aug = mentions.augment(turns, [], pred, role, empty_base)
                if any(tuple(it["cand"]["span"]) == tuple(span) for it in empty_aug):
                    covered_empty_after += 1
                masked = [t for t in gold if not (t["predicate"] == pred and t["role"] == role)]
                base = core.build_slot_candidates(turns, masked, pred, role)
                before = any(tuple(it["cand"]["span"]) == tuple(span) for it in base)
                covered_masked_before += int(before)
                result = mentions.augment(turns, masked, pred, role, base)
                after = any(tuple(it["cand"]["span"]) == tuple(span) for it in result)
                covered_masked_after += int(after)
                prefix = turns[:pred[0] + 1]
                prefix_base = core.build_slot_candidates(prefix, masked, pred, role)
                prefix_aug = mentions.augment(prefix, masked, pred, role, prefix_base)
                if ([it["cand"] for it in prefix_aug[len(prefix_base):]] ==
                        [it["cand"] for it in result[len(base):]]):
                    causal_ok += 1
                self.assertLessEqual(len(result) - len(base), 32, (ri, role))
                self.assertEqual(result[:len(base)], base, (ri, role))
                self.assertGreaterEqual(len(result), len(base))
                base_spans = {tuple(it["cand"]["span"]) for it in base}
                new = result[len(base):]
                self.assertEqual(len({tuple(it["cand"]["span"]) for it in new}), len(new), (ri, role))
                for item in new:
                    cand = item["cand"]
                    self.assertTrue(core.valid_span(turns, cand["span"]), (ri, role))
                    self.assertLess(cand["span"][0], pred[0], (ri, role))
                    self.assertNotIn(tuple(cand["span"]), base_spans, (ri, role))
                    self.assertEqual(cand["is_history"], 1.0, (ri, role))
                    for key, value in cand.items():
                        if key in CORE_FIELDS:
                            continue
                        self.assertTrue(key.startswith("m88_"), (ri, role, key))
                        self.assertIsInstance(value, (int, float), (ri, role, key))
                        self.assertNotIsInstance(value, bool, (ri, role, key))
                        self.assertTrue(math.isfinite(float(value)), (ri, role, key))
                    feats = core.featurize_link(item)
                    self.assertIsInstance(feats, dict, (ri, role))
                    self.assertTrue(all(math.isfinite(float(v)) for v in feats.values()), (ri, role))
        self.assertEqual(total, 25)
        self.assertEqual(covered_masked_before, 10)
        self.assertEqual(covered_masked_after, 25)
        self.assertEqual(covered_empty_after, 25)
        self.assertEqual(causal_ok, 25)
        self.assertLessEqual(covered_empty_before, covered_masked_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)

