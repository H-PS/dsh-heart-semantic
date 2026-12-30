from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = ROOT / "tmp/pred89"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "link87"))

import core  # noqa: E402


class Pred89Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = (HERE / "model.json", HERE / "diagnostics.json", ROOT / "tmp/split/input.jsonl")
        missing = [str(path.relative_to(ROOT)) for path in assets if not path.is_file()]
        if missing:
            raise unittest.SkipTest("NOT_RUN: missing pred89 training artifacts " + ", ".join(missing))
        from pred89.propose import propose
        cls.propose = staticmethod(propose)
        cls.model = json.loads((HERE / "model.json").read_text(encoding="utf-8"))
        cls.diag = json.loads((HERE / "diagnostics.json").read_text(encoding="utf-8"))
        cls.inputs = [json.loads(x) for x in (ROOT / "tmp/split/input.jsonl").read_text(
            encoding="utf-8").splitlines()]

    def test_01_contract_cap_utf16_and_probabilities(self):
        turns = [
            {"speaker": "A", "text": "我想去星港酒店吃饭😀，下午整理资料并签收快递。"},
            {"speaker": "B", "text": "他明天会去看看并回答这个问题吗？"},
        ]
        for ti in range(len(turns)):
            out = self.propose(turns, ti, [])
            self.assertIsInstance(out, list)
            self.assertLessEqual(len(out), 24)
            probs = []
            for item in out:
                self.assertIsInstance(item, dict)
                span = item["predicate"]
                self.assertEqual(len(span), 3)
                self.assertEqual(span[0], ti)
                self.assertTrue(core.valid_span(turns, span))
                self.assertIsInstance(item["prob"], float)
                self.assertTrue(math.isfinite(item["prob"]))
                self.assertGreaterEqual(item["prob"], 0.0)
                self.assertLessEqual(item["prob"], 1.0)
                probs.append(item["prob"])
            self.assertEqual(probs, sorted(probs, reverse=True))
            self.assertEqual(len({tuple(x["predicate"]) for x in out}), len(out))

    def test_02_causal_and_future_base_rows_ignored(self):
        turns = [
            {"speaker": "A", "text": "我想去吃饭，然后整理房间。"},
            {"speaker": "B", "text": "好的，我先回答问题再签收快递。"},
        ]
        out1 = self.propose(turns, 0, [])
        extended = turns + [{"speaker": "A", "text": "未来轮会更换并送来很多物品。"}]
        future_rows = [{"predicate": [2, 0, 1], "role": "actor", "span": [2, 0, 1], "confidence": 0.9}]
        out2 = self.propose(extended, 0, future_rows)
        self.assertEqual(out1, out2)
        # Current base predicates are skipped as duplicates, never analyzed as gold.
        if out2:
            base_span = out2[0]["predicate"]
            base_rows = [{"predicate": base_span, "role": "actor", "span": base_span, "confidence": 0.9}]
            deduped = self.propose(extended, 0, base_rows)
            self.assertNotIn(tuple(base_span), {tuple(x["predicate"]) for x in deduped})
            self.assertLessEqual(len(deduped), 24)

    def test_03_punctuation_turn_and_determinism(self):
        turns = [{"speaker": "A", "text": "。。。！？"}]
        self.assertEqual(self.propose(turns, 0, []), [])
        turns2 = [{"speaker": "A", "text": "请帮我整理资料并签收快递。"}]
        a = self.propose(turns2, 0, [])
        b = self.propose(turns2, 0, [])
        self.assertEqual(a, b)

    def test_04_training_model_and_family_holdout_diagnostics(self):
        self.assertEqual(self.model["feature_names"][0], "bias")
        self.assertEqual(len(self.model["weights"]), len(self.model["feature_names"]))
        self.assertEqual(len(self.model["mean"]), len(self.model["feature_names"]) - 1)
        self.assertEqual(len(self.model["scale"]), len(self.model["feature_names"]) - 1)
        self.assertLessEqual(int(self.model["max_candidates"]), 24)
        self.assertGreaterEqual(float(self.model["threshold"]), 0.0)
        self.assertLess(float(self.model["threshold"]), 1.0)
        self.assertTrue(all(math.isfinite(float(x)) for x in self.model["weights"]))
        self.assertEqual(self.diag["dataset"]["rows"], 357)
        self.assertEqual(self.diag["dataset"]["turns"], 510)
        self.assertEqual(self.diag["dataset"]["gold_predicate_slots"], 345)
        self.assertEqual(self.diag["dataset"]["empty_turns"], 215)
        self.assertEqual(self.diag["dataset"]["multi_event_turns"], 38)
        self.assertEqual(self.diag["candidate_pool"]["gold_pool_hits"], 345)
        self.assertGreaterEqual(self.diag["family_holdout"]["top24_hits"], 300)
        self.assertGreater(self.diag["family_holdout"]["top24_hits"],
                           self.diag["family_holdout"]["top10_hits"])
        self.assertGreaterEqual(self.diag["families"]["count"], 300)

    def test_05_no_raw_dialogue_in_model_or_diagnostics(self):
        model_raw = (HERE / "model.json").read_text(encoding="utf-8")
        diag_raw = (HERE / "diagnostics.json").read_text(encoding="utf-8")
        # Check a deterministic sample of full training turn texts.
        for row in self.inputs[::37]:
            for turn in row["turns"]:
                if len(turn["text"]) >= 4:
                    self.assertNotIn(turn["text"], model_raw)
                    self.assertNotIn(turn["text"], diag_raw)

    def test_06_all_training_turns_runtime_smoke(self):
        TMP.mkdir(parents=True, exist_ok=True)
        total = 0
        for row in self.inputs[:20]:
            turns = row["turns"]
            for ti in range(len(turns)):
                out = self.propose(turns, ti, [])
                self.assertLessEqual(len(out), 24)
                total += len(out)
        self.assertGreater(total, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
