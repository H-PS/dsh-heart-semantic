"""Synthetic tests for diagnosis89/coverage.py (no real corpus)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
COVERAGE = HERE / "coverage.py"


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_cli(input_rows, gold_rows, candidate_rows):
    tmp_root = Path(os.environ.get("TMP", str(HERE.parent / "tmp" / "diagnosis89")))
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix="coverage-test-") as tmp:
        root = Path(tmp)
        inp = root / "input.jsonl"
        gold = root / "gold.jsonl"
        cand = root / "candidates.jsonl"
        out = root / "result.json"
        write_jsonl(inp, input_rows)
        write_jsonl(gold, gold_rows)
        write_jsonl(cand, candidate_rows)
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(COVERAGE),
             "--input", str(inp), "--gold", str(gold),
             "--candidates", str(cand), "--out", str(out)],
            capture_output=True, text=True, encoding="utf-8",
        )
        result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
        raw = out.read_text(encoding="utf-8") if out.exists() else ""
        return proc, result, raw


class CoverageTests(unittest.TestCase):
    def test_exact_recall_historical_counts_and_legality(self):
        inputs = [
            {"dialogue_id": "DIALOGUE_SECRET_XYZ_1", "turns": [
                {"speaker": "A", "text": "我买苹果"},
                {"speaker": "B", "text": "他吃了它"},
            ]},
            {"dialogue_id": "DIALOGUE_SECRET_XYZ_2", "turns": [
                {"speaker": "A", "text": "a😀b"},
            ]},
        ]
        gold = [
            {"dialogue_id": "DIALOGUE_SECRET_XYZ_1", "triples": [
                {"predicate": [0, 1, 3], "role": "theme", "span": [0, 0, 1]},
                {"predicate": [0, 1, 3], "role": "actor", "span": [0, 2, 3]},
                {"predicate": [1, 0, 1], "role": "theme", "span": [0, 1, 3]},
                {"predicate": [1, 1, 2], "role": "actor", "span": [1, 0, 1]},
            ]},
            {"dialogue_id": "DIALOGUE_SECRET_XYZ_2", "triples": [
                {"predicate": [0, 0, 3], "role": "theme", "span": [0, 1, 3]},
            ]},
        ]
        candidates = [
            {"predicates": [
                [0, 1, 3], [0, 1, 3], [1, 0, 1], [1, 1, 2], [0, 0, 1], [1, 0, 1],
            ]},
            {"predicates": [
                [0, 0, 3],
                [0, 0, 2],
                [0, 2, 3],
                [0, 0, 5],
                [0, 3, 3],
                [-1, 0, 1],
                ["0", 0, 1],
                [True, 0, 1],
                {"turn": 0},
                [0, 0],
                [1, 0, 1],
            ]},
        ]
        proc, result, raw = run_cli(inputs, gold, candidates)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIsNotNone(result)
        self.assertEqual(result["dialogues"], 2)
        self.assertEqual(result["gold_triples"], 5)
        self.assertEqual(result["gold_predicates"], 4)
        self.assertEqual(result["historical_triples"], 1)
        self.assertEqual(result["historical_gold_predicates"], 1)
        self.assertEqual(result["candidate_raw"], 17)
        self.assertEqual(result["candidate_valid_raw"], 7)
        self.assertEqual(result["candidate_unique"], 5)
        self.assertEqual(result["candidate_duplicates"], 2)
        self.assertEqual(result["candidate_raw_per_dialogue"], {"min": 6, "max": 11, "mean": 8.5})
        self.assertEqual(result["candidate_unique_per_dialogue"], {"min": 1, "max": 4, "mean": 2.5})
        self.assertEqual(result["exact_hits"], 4)
        self.assertEqual(result["exact_recall"], 1.0)
        self.assertEqual(result["candidate_precision"], 0.8)
        self.assertEqual(result["extra_candidates"], 1)
        self.assertEqual(result["historical_exact_hits"], 1)
        self.assertEqual(result["historical_recall"], 1.0)
        self.assertEqual(result["invalid_total"], 10)
        self.assertEqual(result["invalid_reasons"], {
            "bad_shape": 2,
            "non_integer": 2,
            "turn_out_of_range": 2,
            "bad_range": 1,
            "out_of_range": 1,
            "surrogate_split": 2,
        })
        for key in ("input_sha256", "gold_sha256", "candidates_sha256"):
            self.assertEqual(len(result[key]), 64)
        for secret in ("DIALOGUE_SECRET", "苹果", "😀", "他吃"):
            self.assertNotIn(secret, raw)

    def test_historical_recall_partial(self):
        inputs = [{"turns": [
            {"speaker": "A", "text": "甲乙"},
            {"speaker": "B", "text": "丙丁"},
        ]}]
        gold = [{"triples": [
            {"predicate": [1, 0, 1], "role": "theme", "span": [0, 0, 1]},
            {"predicate": [1, 1, 2], "role": "actor", "span": [1, 0, 1]},
        ]}]
        candidates = [{"predicates": [[1, 1, 2]]}]
        proc, result, _ = run_cli(inputs, gold, candidates)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(result["gold_predicates"], 2)
        self.assertEqual(result["exact_hits"], 1)
        self.assertEqual(result["exact_recall"], 0.5)
        self.assertEqual(result["historical_gold_predicates"], 1)
        self.assertEqual(result["historical_exact_hits"], 0)
        self.assertEqual(result["historical_recall"], 0.0)

    def test_line_count_mismatch_is_explicit_error(self):
        inputs = [{"turns": [{"speaker": "A", "text": "甲"}]}]
        gold = [{"triples": []}, {"triples": []}]
        candidates = [{"predicates": []}]
        proc, result, _ = run_cli(inputs, gold, candidates)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIsNone(result)
        self.assertIn("line count mismatch", proc.stderr)

    def test_damaged_json_and_missing_predicates_fail_without_leak(self):
        tmp_root = Path(os.environ.get("TMP", str(HERE.parent / "tmp" / "diagnosis89")))
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix="coverage-bad-") as tmp:
            root = Path(tmp)
            inp = root / "input.jsonl"
            gold = root / "gold.jsonl"
            cand = root / "candidates.jsonl"
            out = root / "out.json"
            inp.write_text('{"turns": []}' + chr(10), encoding="utf-8")
            gold.write_text('{"triples": []}' + chr(10), encoding="utf-8")
            cand.write_text('SECRET_PAYLOAD_BROKEN' + chr(10), encoding="utf-8")
            cmd = [sys.executable, "-B", "-X", "utf8", str(COVERAGE),
                   "--input", str(inp), "--gold", str(gold),
                   "--candidates", str(cand), "--out", str(out)]
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out.exists())
            self.assertIn("invalid JSON", proc.stderr)
            self.assertNotIn("SECRET_PAYLOAD", proc.stderr)
            cand.write_text('{"wrong": []}' + chr(10), encoding="utf-8")
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(out.exists())
            self.assertIn("predicates", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
