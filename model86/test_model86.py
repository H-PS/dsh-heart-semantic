"""Offline tests for the S86 structural joint model and its CLI entry point.

Run with parser-venv from HEART-R7-S86-Local:
  python -B -X utf8 -m unittest discover -s model86 -p 'test_*.py' -v
"""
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
sys.path[:0] = [str(HERE), str(ROOT / "lab85"), str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import features as F  # noqa: E402
import net  # noqa: E402
import predict as M  # noqa: E402


def u16(text: str) -> list[int]:
    out = [0]
    for ch in text:
        out.append(out[-1] + (2 if ord(ch) > 0xFFFF else 1))
    return out


class FeatureAndBundleTests(unittest.TestCase):
    def test_utf16_offsets_and_feature_geometry(self):
        text = "😀小周把蓝色雨伞靠在门口。"
        offs = F.u16_offsets(text)
        self.assertEqual(offs[:3], [0, 2, 3])
        self.assertEqual(offs[-1], len(text.encode("utf-16-le")) // 2)
        rng = np.random.default_rng(1)
        prob = rng.random((len(text), 9)).astype(np.float32)
        feat = rng.random((len(text), 256)).astype(np.float32)
        option = ((offs[5], offs[7]), (offs[0], offs[3]), (offs[3], offs[5]))
        X, kept = F.extract_features(text, prob, feat, [option], F.make_projections())
        self.assertEqual(kept, [option])
        self.assertEqual(X.shape, (1, F.FEATURE_DIM))
        self.assertTrue(np.isfinite(X).all())

    def test_projections_deterministic_and_shapes(self):
        a = F.make_projections()
        b = F.make_projections()
        self.assertEqual(a["proj_span"].shape, (256, F.PROJ_SPAN_DIM))
        self.assertEqual(a["proj_text"].shape, (256, F.PROJ_TEXT_DIM))
        self.assertEqual(a["proj_std"].shape, (256, F.PROJ_STD_DIM))
        for key in a:
            self.assertTrue(np.array_equal(a[key], b[key]))

    def test_frozen_bundle_hash_and_roundtrip(self):
        config, params, mean, std, proj = M.load_bundle()
        self.assertEqual(mean.shape, (F.FEATURE_DIM,))
        self.assertEqual(std.shape, (F.FEATURE_DIM,))
        self.assertGreater(config["threshold"], 0.0)
        self.assertGreaterEqual(config["max_frames"], 1)
        x = np.zeros((2, F.FEATURE_DIM), dtype=np.float32)
        p = net.predict_proba(x, params, mean, std)
        self.assertEqual(p.shape, (2,))
        self.assertTrue(((p >= 0.0) & (p <= 1.0)).all())


class OfflineCLITests(unittest.TestCase):
    def _run(self, rows, name):
        base = HERE / "tmp" / "model86-test"
        base.mkdir(parents=True, exist_ok=True)
        td = Path(tempfile.mkdtemp(prefix=name + "-", dir=base))
        src = td / "input.jsonl"
        dst = td / "output.jsonl"
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                    "QQ_BRIDGE_TEST_LIVE": "0", "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1"})
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
             "--input", str(src), "--output", str(dst)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
        )
        return proc, src, dst

    def test_offline_new_synthetic_input_schema_determinism_and_no_overwrite(self):
        rows = [json.loads(l) for l in (ROOT / "lab85" / "synthetic.input.jsonl")
                .read_text(encoding="utf-8").splitlines() if l.strip()]
        proc, src, dst = self._run(rows, "cli")
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        lines = dst.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), len(rows))
        for row, line in zip(rows, lines, strict=True):
            data = json.loads(line)
            self.assertEqual(set(data), {"triples"})
            for tri in data["triples"]:
                self.assertEqual(set(tri), {"predicate", "role", "span", "confidence"})
                self.assertIn(tri["role"], ("actor", "theme"))
                self.assertGreaterEqual(tri["confidence"], 0.0)
                self.assertLessEqual(tri["confidence"], 1.0)
                # S86 is strictly current-turn: spans share predicate turn.
                self.assertEqual(tri["span"][0], tri["predicate"][0])
                for key in ("predicate", "span"):
                    turn, start, end = tri[key]
                    self.assertIsInstance(turn, int)
                    self.assertTrue(0 <= turn < len(row["turns"]))
                    offs = u16(row["turns"][turn]["text"])
                    self.assertIn(start, offs)
                    self.assertIn(end, offs)
                    self.assertLess(start, end)
        # Deterministic second run on the same new input.
        env = os.environ.copy()
        env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "QQ_BRIDGE_TEST_LIVE": "0"})
        dst2 = dst.parent / "output2.jsonl"
        proc2 = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
             "--input", str(src), "--output", str(dst2)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr[-800:])
        self.assertEqual(dst.read_bytes(), dst2.read_bytes())
        # Existing target must not be overwritten.
        proc3 = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(HERE / "predict.py"),
             "--input", str(src), "--output", str(dst)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc3.returncode, 0)

    def test_bad_input_schema_rejected(self):
        proc, _src, dst = self._run([{"turns": [{"speaker": "A", "text": ""}]}], "bad")
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
