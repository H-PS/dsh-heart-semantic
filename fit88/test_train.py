from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TMP = ROOT / "tmp/f88"


def load_train_module():
    spec = importlib.util.spec_from_file_location("fit88_train", HERE / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Fit88Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_train_module()
        cls.joint = cls.train.load_joint_module()
        cls.deps = cls.joint.load_dependencies(ROOT)
        cls.inputs = cls.train.load_jsonl(ROOT / "tmp/split/input.jsonl")
        cls.golds = cls.train.load_jsonl(ROOT / "tmp/split/gold.jsonl")
        cls.devbase = cls.train.load_jsonl(ROOT / "tmp/devbase88.jsonl")
        cls.base_data = cls.train.load_json(ROOT / "delivery87/expanded.json")
        cls.model_data = cls.train.load_json(HERE / "model.json")
        cls.diag = cls.train.load_json(HERE / "diagnostics.json")
        cls.base_model = cls.joint.JointModel(cls.base_data)
        cls.slots, cls.features = cls.train.collect_slots(
            cls.inputs, cls.golds, cls.devbase, cls.joint, cls.deps, cls.base_model)
        cls.pairs = cls.train.build_pairs(cls.slots, cls.features, 1.0)

    def test_01_model_preserves_base_and_loads_in_joint88(self):
        self.assertEqual(self.model_data["link"], self.base_data["link"])
        self.assertEqual(self.model_data["accept"], self.base_data["accept"])
        self.assertEqual(self.model_data["predicate_recovery"], self.base_data["predicate_recovery"])
        for key in ("accept_threshold", "recover_empty", "recover_partial",
                    "recover_partial_threshold", "max_recovered_per_turn",
                    "recovered_accept_threshold", "base_retain_margin", "version", "trained_on"):
            self.assertEqual(self.model_data.get(key), self.base_data.get(key))
        joint = self.model_data["joint"]
        self.assertEqual(joint["m88_bias"], 0.0)
        self.assertEqual(joint["m88_fallback_weight"], 0.0)
        self.assertEqual(set(joint["m88_weights"]), set(self.features))
        self.assertEqual(len(self.features), 28)
        self.assertEqual(sum(abs(v) > 1e-12 for v in joint["m88_weights"].values()), 27)
        for name, value in joint["m88_weights"].items():
            self.assertTrue(name.startswith("m88_"))
            self.assertIsInstance(value, (int, float))
            self.assertNotIsInstance(value, bool)
            self.assertTrue(math.isfinite(float(value)))
        loaded = self.joint.JointModel.load(HERE / "model.json")
        self.assertEqual(loaded.m88_weights, joint["m88_weights"])
        self.assertEqual(loaded.link_weights, self.base_model.link_weights)

    def test_02_training_coverage_exact_pairs_and_no_future(self):
        hist = [s for s in self.slots if s["historical"]]
        self.assertEqual(len(self.slots), 94)
        self.assertEqual(len(hist), 25)
        base_hit = sum(any(c["span"] == s["gold_span"] and not c["has_m88"]
                          for c in s["candidates"]) for s in hist)
        aug_hit = sum(any(c["span"] == s["gold_span"] for c in s["candidates"]) for s in hist)
        self.assertEqual((base_hit, aug_hit), (4, 25))
        self.assertEqual(self.diag["coverage"]["historical_predicates_present_upstream"], 8)
        self.assertEqual(self.diag["coverage"]["historical_predicates_missing_upstream"], 17)
        for slot in self.slots:
            self.assertLessEqual(slot["pred"][0], 356)
            for cand in slot["candidates"]:
                self.assertLessEqual(cand["span"][0], slot["pred"][0])
            if slot["historical"]:
                self.assertLess(slot["gold_span"][0], slot["pred"][0])
        counts = self.pairs["counts"]
        self.assertEqual(counts["hist_slots"], 25)
        self.assertEqual(counts["hist_pairs"], 2236)
        self.assertEqual(counts["guard_slots"], 33)
        self.assertEqual(counts["guard_pairs"], 952)
        self.assertEqual(counts["missing_hist_positive"], 0)
        self.assertTrue(set(self.pairs["rows"].tolist()).issubset(set(range(334, 357))))
        self.assertTrue((self.pairs["weights"] > 0).all())

    def test_03_learned_weights_change_scores_and_guard_tradeoff_is_reported(self):
        learned = self.model_data["joint"]["m88_weights"]
        default = self.joint.DEFAULT_JOINT["m88_weights"]
        zero = {name: 0.0 for name in self.features}
        changed = 0
        for slot in self.slots:
            best_learned, _ = self.train.choose_candidate(slot, learned, self.features)
            best_zero, _ = self.train.choose_candidate(slot, zero, self.features)
            changed += int(best_learned[1]["span"] != best_zero[1]["span"])
        self.assertGreater(changed, 0)
        self.assertEqual(changed, self.diag["feature_effect"]["top1_changed_vs_zero"])
        default_metrics = self.diag["baseline_default_joint_prior"]
        learned_oof = self.diag["family_holdout_learned"]
        self.assertGreater(learned_oof["hist_recall_at5"], default_metrics["hist_recall_at5"])
        self.assertGreater(learned_oof["hist_mrr"], default_metrics["hist_mrr"])
        # The linear feature space trades historical recall against guard safety.
        self.assertGreater(learned_oof["guard_false_history"], default_metrics["guard_false_history"])
        self.assertEqual(self.diag["families"]["families"], 23)
        self.assertEqual(self.diag["families"]["shared_turn_hash_count"], 0)
        self.assertEqual(len(self.diag["family_holdout_rows"]), 23)

    def test_04_interface_limitation_is_measured(self):
        process = self.diag["joint88_process_on_training_fold"]
        self.assertEqual(process["default_prior"]["hist_total"], 25)
        self.assertEqual(process["default_prior"]["hist_exact"], 0)
        self.assertEqual(process["learned"]["hist_exact"], 0)
        accept = self.diag["joint88_accept_head_on_training_fold"]
        self.assertGreaterEqual(accept["learned"]["accepted_gold"], accept["default_prior"]["accepted_gold"])
        self.assertTrue(any("m88_bias" in x for x in self.diag["interface_limits"]))
        self.assertTrue(any("predicate" in x for x in self.diag["interface_limits"]))

    def test_05_joint88_cli_loads_model(self):
        TMP.mkdir(parents=True, exist_ok=True)
        inp = TMP / "test-cli-input.jsonl"
        out = TMP / "test-cli-output.jsonl"
        text = "\n".join(
            json.dumps(self.inputs[row], ensure_ascii=False) for row in self.train.TRAIN_ROWS
        ) + "\n"
        inp.write_text(text, encoding="utf-8")
        if out.exists():
            out.unlink()
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "joint88/run.py"),
             "--input", str(inp), "--base", str(ROOT / "tmp/devbase88.jsonl"),
             "--model", str(HERE / "model.json"), "--output", str(out)],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 23)
        self.assertTrue(all(set(r) == {"triples"} and isinstance(r["triples"], list) for r in rows))

    def test_06_diagnostics_contain_no_raw_dialogue_and_reproduce(self):
        raw = (HERE / "diagnostics.json").read_text(encoding="utf-8")
        for row in self.train.TRAIN_ROWS:
            for turn in self.inputs[row]["turns"]:
                self.assertNotIn(turn["text"], raw)
        out_model = TMP / "repro-model.json"
        out_diag = TMP / "repro-diagnostics.json"
        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "train.py"),
             "--model-out", str(out_model), "--diagnostics-out", str(out_diag)],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(out_model.read_text(encoding="utf-8")), self.model_data)
        self.assertEqual(json.loads(out_diag.read_text(encoding="utf-8")), self.diag)


if __name__ == "__main__":
    unittest.main(verbosity=2)
