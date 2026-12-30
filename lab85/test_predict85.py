"""Offline synthetic checks for lab85/predict85.py.

Run with parser-venv:
  python -B -X utf8 -m unittest discover -s lab85 -p 'test_*.py' -v
Set HEART_S85_ENCODER_TEST=1 to include the unseen-text CLI test, which
spawns the local llmlingua-venv encoder child (still offline).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import predict85 as P  # noqa: E402


class GeometryAndBindingTests(unittest.TestCase):
    def test_utf16_geometry_and_slice(self):
        text = "😀好呀"
        self.assertEqual(P.u16_offsets(text), [0, 2, 3, 4])
        self.assertEqual(P.slice_u16(text, 0, 2), "😀")
        self.assertEqual(P.slice_u16(text, 2, 4), "好呀")

    def test_reference_detection(self):
        self.assertEqual(P.reference_kind("他"), ("pronoun", None))
        self.assertEqual(P.reference_kind("这只怀表"), ("demonstrative", "怀表"))
        self.assertEqual(P.reference_kind("那本书"), ("demonstrative", "书"))
        self.assertEqual(P.reference_kind("车把上那只松动的车铃"), (None, None))
        self.assertEqual(P.reference_kind("这样"), (None, None))

    def test_np_expansion_keeps_modifiers(self):
        text = "修车铺的老贺把一辆掉链子的旧自行车推到了屋檐下。"
        left, right = P.expand_left(text, 0, 6)
        self.assertEqual((left, right), (0, 6))
        text2 = "修表师傅老梁把那块停在四点十分的老式怀表收进了绒布盒。"
        left, right = P.expand_left(text2, 5, 6)
        self.assertEqual((left, right), (0, 6))
        left, right = P.expand_left(text2, 18, 20)
        self.assertEqual((left, right), (7, 20))

    def test_pronoun_and_demonstrative_resolution_are_causal(self):
        turns = [
            {"speaker": "A", "text": "修表师傅老梁把那块停在四点十分的老式怀表收进了绒布盒。"},
            {"speaker": "B", "text": "他刚才拆开了这只怀表。"},
        ]
        notes = [{"actor": [{"span": [0, 0, 6], "score": 0.95}],
                  "theme": [{"span": [0, 7, 20], "score": 0.95}]}]
        actor, score, how = P.resolve_span("actor", [1, 0, 1], turns, 1, notes)
        self.assertEqual((actor, how), ([0, 0, 6], "history"))
        self.assertGreaterEqual(score, 0.5)
        theme, score, how = P.resolve_span("theme", [1, 6, 10], turns, 1, notes)
        self.assertEqual((theme, how), ([0, 7, 20], "lexical"))

    def test_first_turn_has_no_future_overflow(self):
        self.assertEqual(list(P.chunks("嗯。")), [(0, "嗯。")])


@unittest.skipUnless(os.environ.get("HEART_S85_ENCODER_TEST") == "1",
                     "set HEART_S85_ENCODER_TEST=1 for unseen-text CLI probe")
class CLITest(unittest.TestCase):
    def test_unseen_input_cli_and_no_overwrite(self):
        rows = [
            {"turns": [
                {"speaker": "A", "text": "值夜班的小陈把一盒旧唱片放进了储物柜。"},
                {"speaker": "B", "text": "他随后锁好了柜门。"},
            ]},
            {"turns": [{"speaker": "A", "text": "嗯。"}]},
            {"turns": [
                {"speaker": "A", "text": "😀小周把蓝色雨伞靠在门口。"},
                {"speaker": "B", "text": "她说明天再带走。"},
            ]},
        ]
        P.TMP_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cli-test-", dir=P.TMP_ROOT) as td:
            folder = Path(td)
            src = folder / "input.jsonl"
            dst = folder / "output.jsonl"
            src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                           encoding="utf-8")
            env = os.environ.copy()
            env.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
                        "QQ_BRIDGE_TEST_LIVE": "0"})
            proc = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(HERE / "predict85.py"),
                 "--input", str(src), "--output", str(dst)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-500:])
            lines = dst.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), len(rows))
            for row, line in zip(rows, lines, strict=True):
                data = json.loads(line)
                self.assertEqual(set(data), {"triples"})
                for triple in data["triples"]:
                    self.assertEqual(set(triple),
                                     {"predicate", "role", "span", "confidence"})
                    self.assertIn(triple["role"], ("actor", "theme"))
                    self.assertGreaterEqual(triple["confidence"], 0.0)
                    self.assertLessEqual(triple["confidence"], 1.0)
                    for key in ("predicate", "span"):
                        turn, start, end = triple[key]
                        self.assertIsInstance(turn, int)
                        self.assertTrue(0 <= turn < len(row["turns"]))
                        offsets = P.u16_offsets(row["turns"][turn]["text"])
                        self.assertIn(start, offsets)
                        self.assertIn(end, offsets)
                        self.assertLess(start, end)
                    self.assertLessEqual(triple["span"][0], triple["predicate"][0])
            again = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", str(HERE / "predict85.py"),
                 "--input", str(src), "--output", str(dst)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(again.returncode, 0)


if __name__ == "__main__":
    unittest.main()
