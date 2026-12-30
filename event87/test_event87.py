"""Offline tests for event87 wide proposal, judgments, binding and CLI."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
sys.path[:0] = [str(HERE), str(ROOT / "strict86"), str(ROOT / "model86"),
                str(ROOT / "lab85"), str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import judgment as J  # noqa: E402
import predict as E  # noqa: E402
from proposal import propose_wide, BUDGET  # noqa: E402


def u16(text: str) -> list[int]:
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


class ProposalTests(unittest.TestCase):
    def test_wide_proposal_emoji_geometry_nonoverlap_and_dedup(self):
        text = "😀小周把蓝色雨伞靠在门口，随后又把旧唱片收进柜子。"
        rng = np.random.default_rng(87)
        prob = rng.random((len(text), 9)).astype(np.float32)
        opts = propose_wide(text, prob)
        self.assertGreater(len(opts), 20)
        self.assertLessEqual(len(opts), BUDGET)
        self.assertEqual(len(opts), len(set(opts)))
        offs = set(u16(text))
        for opt in opts:
            self.assertEqual(len(opt), 3)
            spans = []
            for left, right in opt:
                self.assertIn(left, offs); self.assertIn(right, offs)
                self.assertLess(left, right)
                spans.append((left, right))
            for i in range(3):
                for j in range(i + 1, 3):
                    a, b = spans[i]; c, d = spans[j]
                    self.assertFalse(a < d and c < b, "roles/predicate overlap")

    def test_short_or_bad_shape(self):
        self.assertEqual(propose_wide("嗯。", np.zeros((2, 9), dtype=np.float32)), [])
        with self.assertRaises(ValueError):
            propose_wide("你好呀", np.zeros((4, 9), dtype=np.float32))


class BindingAndJudgmentTests(unittest.TestCase):
    def test_predicate_bound_raw_gold_is_preserved(self):
        import gold as G
        triples = [
            {"predicate": [0, 4, 5], "role": "actor", "span": [0, 0, 1]},
            {"predicate": [0, 4, 5], "role": "theme", "span": [0, 5, 9]},
            {"predicate": [0, 10, 12], "role": "actor", "span": [0, 2, 3]},
            {"predicate": [0, 10, 12], "role": "theme", "span": [0, 12, 15]},
        ]
        frames = G.bind_turn_frames(triples, 0)
        self.assertEqual(frames, {((0, 4, 5), (0, 0, 1), (0, 5, 9)),
                                  ((0, 10, 12), (0, 2, 3), (0, 12, 15))})
        self.assertIsNone(G.bind_turn_frames([triples[0]], 0))

    def test_sidecar_polarity_modality_quotation(self):
        neg = J.judge_turn("小岑没有把厨房的盘子洗干净。")
        self.assertEqual(neg["polarity"], "negated"); self.assertTrue(neg["negation"])
        hyp = J.judge_turn("如果明天大雨，我就把花盆搬进客厅。")
        self.assertEqual(hyp["modality"], "hypothetical"); self.assertTrue(hyp["hypothetical"])
        rep = J.judge_turn("小陶告诉我：“我已经把梯子还给邻居了。”")
        self.assertEqual(rep["modality"], "reported"); self.assertTrue(rep["quotation"])
        self.assertTrue(rep["reported_speech"])
        plain = J.judge_turn("小周把蓝色雨伞靠在门口。")
        self.assertEqual(plain["modality"], "factual"); self.assertEqual(plain["polarity"], "affirmed")
        out = J.analyze_dialogue([{"speaker": "A", "text": "小岑没有把盘子洗干净。"}],
                                 [{"predicate": [0, 3, 4], "role": "actor", "span": [0, 0, 2], "confidence": 0.8}])
        self.assertEqual(len(out["frames"]), 1)
        self.assertEqual(out["frames"][0]["polarity"], "negated")


class OfflineCLITests(unittest.TestCase):
    def test_bundle_and_serving_hash(self):
        conf, params, mean, std, proj = E.load_bundle()
        self.assertEqual(conf["threshold"], 0.05)
        self.assertEqual(mean.shape, (108,))
        self.assertEqual(conf["candidate_budget"], 256)

    def test_real_new_synthetic_input_cli_sidecar_no_overwrite(self):
        rows = [json.loads(l) for l in (ROOT / "lab85" / "synthetic.input.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        base = ROOT / "tmp" / "event87"
        base.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix="test-cli-", dir=base))
        src = td / "input.jsonl"
        dst = td / "output.jsonl"
        side = td / "sidecar.jsonl"
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                    "QQ_BRIDGE_TEST_LIVE": "0", "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
               "--input", str(src), "--output", str(dst), "--sidecar", str(side)]
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        lines = dst.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(rows))
        for row, line in zip(rows, lines, strict=True):
            data = json.loads(line)
            self.assertEqual(set(data), {"triples"})
            for tri in data["triples"]:
                self.assertEqual(set(tri), {"predicate", "role", "span", "confidence"})
                self.assertIn(tri["role"], ("actor", "theme"))
                self.assertEqual(tri["span"][0], tri["predicate"][0])
                for key in ("predicate", "span"):
                    t, a, b = tri[key]
                    self.assertTrue(0 <= t < len(row["turns"]))
                    offs = u16(row["turns"][t]["text"])
                    self.assertIn(a, offs); self.assertIn(b, offs); self.assertLess(a, b)
        side_rows = [json.loads(l) for l in side.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(side_rows), len(rows))
        self.assertIn("polarity", side_rows[0]["turns"][0])
        again = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertNotEqual(again.returncode, 0)


if __name__ == "__main__":
    unittest.main()
