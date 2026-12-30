"""Offline self-tests for link87. All dialogue fixtures here are synthetic."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from core import slice_u16, surface, u16_offsets, valid_span  # noqa: E402
from rerank import Model, normalize_base_row, predict_dialogue  # noqa: E402


def load_jsonl(path: Path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def dump_jsonl(path: Path, rows):
    Path(path).write_text("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in rows), encoding="utf-8")


def by_role(triples, role):
    return [t for t in triples if t["role"] == role]


class Link87Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = ROOT / "tmp" / "link87"
        cls.runtime.mkdir(parents=True, exist_ok=True)
        cls.model_path = HERE / "model.json"
        cls.model_sha = hashlib.sha256(cls.model_path.read_bytes()).hexdigest()
        cls.model = Model.load(cls.model_path)

    def tmpdir(self):
        td = tempfile.TemporaryDirectory(prefix="case-", dir=self.runtime / "temp")
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def run_cli(self, input_rows, base_lines, model=None, extra_args=None, cwd=None):
        td = self.tmpdir()
        inp, base, out = td / "in.jsonl", td / "base.jsonl", td / "out.jsonl"
        dump_jsonl(inp, input_rows)
        if isinstance(base_lines, str):
            base.write_text(base_lines, encoding="utf-8")
        elif all(isinstance(x, str) for x in base_lines):
            base.write_text("\n".join(base_lines) + "\n", encoding="utf-8")
        else:
            dump_jsonl(base, base_lines)
        env = os.environ.copy()
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "QQ_BRIDGE_TEST_LIVE": "0",
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
        cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "rerank.py"),
               "--input", str(inp), "--base", str(base), "--output", str(out)]
        if model is not None:
            cmd += ["--model", str(model)]
        if extra_args:
            cmd += list(extra_args)
        proc = subprocess.run(cmd, cwd=str(cwd or ROOT), env=env, capture_output=True, text=True)
        return proc, out, td

    def test_01_model_contract_runtime_purity_and_hash(self):
        m = self.model
        self.assertEqual(len(m.link_features), len(m.link_weights))
        self.assertEqual(len(m.accept_features), len(m.accept_weights))
        self.assertEqual(len(m.pred_features), len(m.pred_weights))
        self.assertTrue(0 < m.accept_threshold < 1 and 0 < m.pred_threshold < 1)
        payload = json.loads(self.model_path.read_text(encoding="utf-8"))
        meta = payload["metadata"]
        self.assertGreaterEqual(payload["training_dialogues"], 334)
        self.assertEqual(meta["slot_kinds"]["hist_pronoun"], 24)
        for name in ("core.py", "rerank.py"):
            text = (HERE / name).read_text(encoding="utf-8")
            for forbidden in ("hold87", "independent86", "requests", "urllib", "socket", "http://", "https://", "openai", "transformers"):
                self.assertNotIn(forbidden, text, f"{name} contains forbidden runtime token {forbidden}")
            tree = ast.parse(text)
            allowed = {"__future__", "argparse", "json", "math", "statistics", "sys", "pathlib", "re", "core"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertIn(alias.name.split(".")[0], allowed)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split(".")[0], allowed)
        self.assertEqual(hashlib.sha256(self.model_path.read_bytes()).hexdigest(), self.model_sha)

    def test_02_cli_schema_utf16_and_determinism(self):
        emoji = "😀小周在图书馆看书。"
        self.assertEqual(u16_offsets(emoji)[:4], [0, 2, 3, 4])
        self.assertEqual(slice_u16(emoji, 2, 4), "小周")
        self.assertEqual(slice_u16(emoji, 8, 9), "看")
        self.assertFalse(valid_span([{"speaker": "A", "text": emoji}], [0, 1, 3]))
        self.assertTrue(valid_span([{"speaker": "A", "text": emoji}], [0, 2, 4]))
        rows = [
            {"turns": [{"speaker": "A", "text": emoji}]},
            {"turns": [{"speaker": "A", "text": "新来的小陆今天没来。"}, {"speaker": "B", "text": "听说她忘带了门禁卡。"}]},
        ]
        # First base uses code-point offsets (stale/wrong for emoji) and must be dropped;
        # second row is empty and exercises recovery through CLI.
        bases = [{"triples": [{"predicate": [0, 7, 8], "role": "actor", "span": [0, 1, 3], "confidence": 0.9}]}, {"triples": []}]
        p1, out1, _ = self.run_cli(rows, bases)
        self.assertEqual(p1.returncode, 0, p1.stderr)
        data1 = out1.read_bytes()
        parsed = load_jsonl(out1)
        self.assertEqual(len(parsed), 2)
        for row, src in zip(parsed, rows):
            self.assertEqual(set(row), {"triples"})
            for t in row["triples"]:
                self.assertEqual(set(t), {"predicate", "role", "span", "confidence"})
                self.assertIn(t["role"], ("actor", "theme"))
                self.assertTrue(valid_span(src["turns"], t["predicate"]))
                self.assertTrue(valid_span(src["turns"], t["span"]))
                self.assertTrue(0.0 <= t["confidence"] <= 1.0)
                surface(src["turns"], t["span"]).encode("utf-16-le", "strict")
        second = parsed[1]["triples"]
        actor = by_role(second, "actor")
        theme = by_role(second, "theme")
        self.assertTrue(actor and surface(rows[1]["turns"], actor[0]["span"]) == "新来的小陆")
        self.assertTrue(theme and surface(rows[1]["turns"], theme[0]["span"]) == "门禁卡")
        p2, out2, _ = self.run_cli(rows, bases)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertEqual(data1, out2.read_bytes())
        self.assertEqual(hashlib.sha256(self.model_path.read_bytes()).hexdigest(), self.model_sha)

    def test_03_history_actor_link_both_speaker_modes(self):
        for second_speaker in ("A", "B"):
            with self.subTest(second_speaker=second_speaker):
                turns = [{"speaker": "A", "text": "小纪刚从外面回来。"}, {"speaker": second_speaker, "text": "他带了什么东西？"}]
                base = normalize_base_row([{"predicate": [1, 1, 2], "role": "actor", "span": [1, 0, 1], "confidence": 0.62}], turns)
                out, stats = predict_dialogue(turns, base, self.model)
                actor = by_role(out, "actor")
                self.assertEqual(len(actor), 1)
                self.assertEqual(actor[0]["span"], [0, 0, 2])
                self.assertEqual(surface(turns, actor[0]["span"]), "小纪")
                self.assertEqual(stats["linked_history"], 1)
                self.assertGreater(actor[0]["confidence"], 0.5)

    def test_04_history_disposal_object_link_both_speaker_modes(self):
        for second_speaker in ("A", "B"):
            with self.subTest(second_speaker=second_speaker):
                turns = [{"speaker": "A", "text": "小岑把旧钥匙放在前台了。"}, {"speaker": second_speaker, "text": "你看到它了吗？"}]
                base = normalize_base_row([
                    {"predicate": [1, 1, 3], "role": "actor", "span": [1, 0, 1], "confidence": 0.9},
                    {"predicate": [1, 1, 3], "role": "theme", "span": [1, 3, 4], "confidence": 0.62},
                ], turns)
                out, stats = predict_dialogue(turns, base, self.model)
                actor, theme = by_role(out, "actor"), by_role(out, "theme")
                self.assertEqual(actor[0]["span"], [1, 0, 1])  # second-person actor stays
                self.assertEqual(theme[0]["span"], [0, 3, 6])
                self.assertEqual(surface(turns, theme[0]["span"]), "旧钥匙")
                self.assertEqual(stats["linked_history"], 1)
                # A prior theme supplied by upstream must not force pronoun retention.
                with_prior = base + [
                    {"predicate": [0, 6, 7], "role": "actor", "span": [0, 0, 2], "confidence": 0.9},
                    {"predicate": [0, 6, 7], "role": "theme", "span": [0, 3, 6], "confidence": 0.9},
                ]
                out2, _ = predict_dialogue(turns, with_prior, self.model)
                self.assertEqual(by_role(out2, "theme")[-1]["span"], [0, 3, 6])

    def test_05_missing_event_and_missing_slot_recovery(self):
        cases = [
            ([{"speaker": "A", "text": "小纪刚从外面回来。"}, {"speaker": "B", "text": "他带了什么东西？"}], "带", [1, 1, 2], "小纪", [0, 0, 2]),
            ([{"speaker": "A", "text": "新来的小陆今天没来。"}, {"speaker": "B", "text": "听说她忘带了门禁卡。"}], "忘带", [1, 3, 5], "新来的小陆", [0, 0, 5]),
        ]
        for turns, pred_surf, pred_span, actor_surf, actor_span in cases:
            with self.subTest(actor_surf=actor_surf):
                out, stats = predict_dialogue(turns, [], self.model)
                preds = {tuple(t["predicate"]) for t in out}
                self.assertIn(tuple(pred_span), preds)
                self.assertEqual(surface(turns, pred_span), pred_surf)
                actor = by_role(out, "actor")[0]
                self.assertEqual(actor["span"], actor_span)
                self.assertEqual(surface(turns, actor["span"]), actor_surf)
                self.assertEqual(stats["recovered_predicates"], 1)
                self.assertGreaterEqual(stats["recovered_slots"], 2)
        # Slot missing while the other upstream role survives.
        turns = cases[1][0]
        partial = normalize_base_row([{"predicate": [1, 3, 5], "role": "theme", "span": [1, 6, 9], "confidence": 0.8}], turns)
        out, _ = predict_dialogue(turns, partial, self.model)
        actor = by_role(out, "actor")[0]
        self.assertEqual(actor["span"], [0, 0, 5])
        self.assertEqual(surface(turns, actor["span"]), "新来的小陆")

    def test_06_reject_and_unresolved_pronoun_fallback(self):
        turns = [{"speaker": "A", "text": "今天天气不错。"}]
        bad = normalize_base_row([{"predicate": [0, 1, 3], "role": "theme", "span": [0, 4, 5], "confidence": 0.9}], turns)
        out, stats = predict_dialogue(turns, bad, self.model)
        self.assertEqual(out, [])
        self.assertGreaterEqual(stats["rejected"], 1)
        # An unresolved explicit pronoun with no antecedent stays unchanged.
        turns2 = [{"speaker": "A", "text": "他来了。"}]
        p = normalize_base_row([{"predicate": [0, 1, 2], "role": "actor", "span": [0, 0, 1], "confidence": 0.9}], turns2)
        out2, stats2 = predict_dialogue(turns2, p, self.model)
        actor = by_role(out2, "actor")
        self.assertEqual(actor[0]["span"], [0, 0, 1])
        self.assertEqual(stats2["rejected"], 0)

    def test_07_future_invariance_turns_and_predicates(self):
        short_turns = [{"speaker": "A", "text": "小纪刚从外面回来。"}, {"speaker": "A", "text": "他带了什么东西？"}]
        short_base_raw = [{"triples": [{"predicate": [1, 1, 2], "role": "actor", "span": [1, 0, 1], "confidence": 0.62}]}]
        short_base = normalize_base_row(short_base_raw[0], short_turns)
        short_out, _ = predict_dialogue(short_turns, short_base, self.model)
        self.assertEqual(by_role(short_out, "actor")[0]["span"], [0, 0, 2])

        long_turns = short_turns + [
            {"speaker": "B", "text": "小岑把旧雨伞放在门厅了。"},
            {"speaker": "A", "text": "你看到它了吗？"},
        ]
        other_future = [
            {"speaker": "B", "text": "小李把透明水杯放在窗台了。"},
            {"speaker": "A", "text": "她拿走了那只杯子。"},
        ]
        future_base = [
            {"predicate": [2, 6, 7], "role": "actor", "span": [2, 0, 2], "confidence": 0.9},
            {"predicate": [2, 6, 7], "role": "theme", "span": [2, 3, 6], "confidence": 0.9},
            {"predicate": [3, 1, 3], "role": "actor", "span": [3, 0, 1], "confidence": 0.9},
            {"predicate": [3, 1, 3], "role": "theme", "span": [3, 3, 4], "confidence": 0.9},
            # Future predicate timestamp, historical span: must not leak into turn 1.
            {"predicate": [2, 0, 1], "role": "actor", "span": [0, 0, 2], "confidence": 0.99},
        ]
        alt_base = [
            {"predicate": [2, 7, 8], "role": "actor", "span": [2, 0, 2], "confidence": 0.9},
            {"predicate": [2, 7, 8], "role": "theme", "span": [2, 3, 7], "confidence": 0.9},
            {"predicate": [3, 1, 3], "role": "actor", "span": [3, 0, 1], "confidence": 0.9},
            {"predicate": [3, 1, 3], "role": "theme", "span": [3, 4, 8], "confidence": 0.9},
            {"predicate": [2, 0, 1], "role": "theme", "span": [1, 1, 3], "confidence": 0.99},
        ]
        pref_long, _ = predict_dialogue(long_turns, normalize_base_row(short_base + future_base, long_turns), self.model)
        pref_alt, _ = predict_dialogue(short_turns + other_future, normalize_base_row(short_base + alt_base, short_turns + other_future), self.model)
        self.assertEqual([t for t in pref_long if t["predicate"][0] <= 1], short_out)
        self.assertEqual([t for t in pref_alt if t["predicate"][0] <= 1], short_out)
        # Repeat is byte-for-byte deterministic in structured values.
        repeat, _ = predict_dialogue(long_turns, normalize_base_row(short_base + future_base, long_turns), self.model)
        self.assertEqual(pref_long, repeat)

    def test_08_missing_corrupt_stale_and_extra_base_fallbacks(self):
        rows = [{"speaker": "A", "text": "小周在图书馆看书。"}]
        one = [{"turns": rows}]
        # Two input dialogues, malformed first base line + missing second -> two safe fallbacks.
        proc, out, td = self.run_cli(
            [{"turns": rows}, {"turns": [{"speaker": "B", "text": "天都黑了。"}]}],
            "{not-json\n", extra_args=["--stats-json", str(self.tmpdir() / "stats.json")])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        parsed = load_jsonl(out)
        self.assertEqual(len(parsed), 2)
        for row in parsed:
            self.assertIsInstance(row.get("triples"), list)
        # Extra trailing base lines are ignored with a warning; output stays aligned.
        proc2, out2, _ = self.run_cli(one, [{"triples": []}, {"triples": [{"predicate": [0, 1, 2], "role": "actor", "span": [0, 0, 1], "confidence": 0.9}]}])
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertEqual(len(load_jsonl(out2)), 1)
        self.assertIn("ignored 1 extra base", proc2.stderr)
        # Stale/corrupt model is rejected explicitly.
        bad_model = self.tmpdir() / "bad.json"
        bad_model.write_text("{}", encoding="utf-8")
        proc3, _, _ = self.run_cli(one, [{"triples": []}], model=bad_model)
        self.assertNotEqual(proc3.returncode, 0)
        self.assertIn("bad link87 model", proc3.stderr)

    def test_09_invalid_input_and_no_overwrite(self):
        bad_cases = [
            {"turns": [], "extra": 1},
            {"turns": []},
            {"turns": [{"speaker": "", "text": "x"}]},
            {"turns": [{"speaker": "A", "text": "   "}]},
            {"turns": [{"speaker": "A", "text": "x", "gold": []}]},
        ]
        for row in bad_cases:
            with self.subTest(row=row):
                proc, _, _ = self.run_cli([row], [{"triples": []}])
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("invalid input line 1", proc.stderr)
        # Existing target output is never overwritten.
        td = self.tmpdir()
        inp, base, out = td / "i.jsonl", td / "b.jsonl", td / "o.jsonl"
        dump_jsonl(inp, [{"turns": [{"speaker": "A", "text": "天都黑了。"}]}])
        dump_jsonl(base, [{"triples": []}])
        out.write_text("sentinel", encoding="utf-8")
        env = os.environ.copy(); env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE / "rerank.py"), "--input", str(inp), "--base", str(base), "--output", str(out)], capture_output=True, text=True, env=env)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("refusing to overwrite", proc.stderr)
        self.assertEqual(out.read_text(encoding="utf-8"), "sentinel")

    def test_10_train_three_arg_interface_accepts_appended_synthetic_data(self):
        td = self.tmpdir()
        train_inputs = [
            {"turns": [{"speaker": "A", "text": "小陆忘带了门禁卡。"}]},
            {"turns": [{"speaker": "A", "text": "小岑把旧钥匙放在前台了。"}]},
            {"turns": [{"speaker": "A", "text": "小纪刚从外面回来。"}, {"speaker": "A", "text": "他带了什么东西？"}]},
            {"turns": [{"speaker": "A", "text": "小纪刚从外面回来。"}, {"speaker": "B", "text": "他带了什么东西？"}]},
            {"turns": [{"speaker": "A", "text": "天都黑了。"}]},
            {"turns": [{"speaker": "A", "text": "新来的小陆今天没来。"}, {"speaker": "B", "text": "听说她忘带了门禁卡。"}]},
            {"turns": [{"speaker": "A", "text": "小岑把旧钥匙放在前台了。"}, {"speaker": "B", "text": "你看到它了吗？"}]},
            # Appended synthetic example (same schema, new entity names).
            {"turns": [{"speaker": "A", "text": "小唐把蓝色水杯放在桌上了。"}, {"speaker": "A", "text": "你看到它了吗？"}]},
        ]
        train_gold = [
            {"triples": [{"predicate": [0, 2, 4], "role": "actor", "span": [0, 0, 2]}, {"predicate": [0, 2, 4], "role": "theme", "span": [0, 5, 8]}]},
            {"triples": [{"predicate": [0, 6, 7], "role": "actor", "span": [0, 0, 2]}, {"predicate": [0, 6, 7], "role": "theme", "span": [0, 3, 6]}]},
            {"triples": [{"predicate": [1, 1, 2], "role": "actor", "span": [0, 0, 2]}, {"predicate": [1, 1, 2], "role": "theme", "span": [1, 3, 7]}]},
            {"triples": [{"predicate": [1, 1, 2], "role": "actor", "span": [0, 0, 2]}, {"predicate": [1, 1, 2], "role": "theme", "span": [1, 3, 7]}]},
            {"triples": []},
            {"triples": [{"predicate": [1, 3, 5], "role": "actor", "span": [0, 0, 5]}, {"predicate": [1, 3, 5], "role": "theme", "span": [1, 6, 9]}]},
            {"triples": [
                {"predicate": [0, 6, 7], "role": "actor", "span": [0, 0, 2]}, {"predicate": [0, 6, 7], "role": "theme", "span": [0, 3, 6]},
                {"predicate": [1, 1, 3], "role": "actor", "span": [1, 0, 1]}, {"predicate": [1, 1, 3], "role": "theme", "span": [0, 3, 6]},
            ]},
            {"triples": [
                {"predicate": [0, 7, 8], "role": "actor", "span": [0, 0, 2]}, {"predicate": [0, 7, 8], "role": "theme", "span": [0, 3, 7]},
                {"predicate": [1, 1, 3], "role": "actor", "span": [1, 0, 1]}, {"predicate": [1, 1, 3], "role": "theme", "span": [0, 3, 7]},
            ]},
        ]
        inp, gold, out_model = td / "train.input.jsonl", td / "train.gold.jsonl", td / "tiny-model.json"
        dump_jsonl(inp, train_inputs)
        dump_jsonl(gold, train_gold)
        env = os.environ.copy()
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "QQ_BRIDGE_TEST_LIVE": "0",
                    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"})
        proc = subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE / "train.py"),
                               "--input", str(inp), "--gold", str(gold), "--out", str(out_model)],
                              cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=90)
        self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
        trained = Model.load(out_model)
        payload = json.loads(out_model.read_text(encoding="utf-8"))
        self.assertEqual(payload["training_dialogues"], len(train_inputs))
        self.assertEqual(payload["metadata"]["slot_kinds"]["hist_pronoun"], 10)  # 5 prior-turn slots incl. same-speaker copies
        self.assertEqual(len(trained.link_features), len(trained.link_weights))
        # The freshly trained tiny model is independently loadable at runtime.
        p2, out2, _ = self.run_cli([{"turns": train_inputs[2]["turns"]}], [{"triples": []}], model=out_model)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertEqual(len(load_jsonl(out2)), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
