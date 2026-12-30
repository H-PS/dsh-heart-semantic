"""Offline self-tests for causal86 (synthetic anonymous examples only).

Run: parser-venv python -B -X utf8 causal86/test_causal86.py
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
S86 = HERE.parent
WORK = S86.parent
sys.path.insert(0, str(HERE))

from causal_core import (build_candidates, history_mentions, slice_u16, surface,  # noqa: E402
                         u16_offsets)
from rerank import Model, predict_dialogue  # noqa: E402


def span_of(text: str, sub: str, occurrence: int = 0) -> list[int]:
    idx = -1
    start = 0
    for _ in range(occurrence + 1):
        idx = text.find(sub, start)
        if idx < 0:
            raise ValueError(sub)
        start = idx + 1
    off = u16_offsets(text)
    return [off[idx], off[idx + len(sub)]]


def child_env() -> dict:
    env = os.environ.copy()
    tmp = S86 / "tmp" / "causal86" / "selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    env.update({
        "TMP": str(tmp), "TEMP": str(tmp), "TMPDIR": str(tmp),
        "QQ_BRIDGE_TEST_LIVE": "0",
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
    return env


def run_cli(turns_rows, base_text, extra_args=None):
    tmp = S86 / "tmp" / "causal86" / "selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    td = tempfile.TemporaryDirectory(prefix="selftest-", dir=tmp)
    folder = Path(td.name)
    inp = folder / "in.jsonl"
    base = folder / "base.jsonl"
    out = folder / "out.jsonl"
    inp.write_text("".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n" for t in turns_rows), encoding="utf-8")
    base.write_text(base_text, encoding="utf-8")
    cmd = [sys.executable, "-B", "-X", "utf8", str(HERE / "rerank.py"),
           "--input", str(inp), "--base", str(base), "--output", str(out)]
    if extra_args:
        cmd += extra_args
    proc = subprocess.run(cmd, cwd=str(S86), env=child_env(), capture_output=True, text=True, check=False)
    rows = None
    if out.is_file():
        rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    return proc, rows, folder, td


class Causal86Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Model.load(HERE / "model.json")
        cls.model_data = json.loads((HERE / "model.json").read_text(encoding="utf-8"))

    def test_01_model_contract(self):
        self.assertEqual(self.model_data["version"], "causal86-historical-role-rerank-v1")
        self.assertEqual(len(self.model.link_features), len(self.model.link_weights))
        self.assertEqual(len(self.model.accept_features), len(self.model.accept_weights))
        self.assertTrue(0.0 < self.model.accept_threshold < 1.0)
        self.assertNotIn("talkDev", self.model_data["trained_on"])
        meta = self.model_data["metadata"]
        self.assertGreater(meta["link_oof_top1_accuracy_covered"], 0.85)
        self.assertGreater(meta["accept_threshold_cv_f1"], 0.80)

    def test_02_pronoun_links_to_prior_same_role_speaker(self):
        turns = [
            {"speaker": "A", "text": "小林把旧雨伞放在门边。"},
            {"speaker": "B", "text": "他后来拿走了那把雨伞。"},
        ]
        a0 = span_of(turns[0]["text"], "小林")
        o0 = span_of(turns[0]["text"], "旧雨伞")
        p0 = span_of(turns[0]["text"], "放")
        p1 = span_of(turns[1]["text"], "拿走")
        actor1 = span_of(turns[1]["text"], "他")
        theme1 = span_of(turns[1]["text"], "那把雨伞")
        base = [
            {"predicate": [0] + p0, "role": "actor", "span": [0] + a0, "confidence": 0.95},
            {"predicate": [0] + p0, "role": "theme", "span": [0] + o0, "confidence": 0.95},
            {"predicate": [1] + p1, "role": "actor", "span": [1] + actor1, "confidence": 0.6},
            {"predicate": [1] + p1, "role": "theme", "span": [1] + theme1, "confidence": 0.8},
        ]
        text = "".join(json.dumps({"turns": t}, ensure_ascii=False) + "\n" for t in [turns])
        base_text = json.dumps({"triples": base}, ensure_ascii=False) + "\n"
        proc, rows, _folder, td = run_cli([turns], base_text)
        try:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(len(rows), 1)
            triples = rows[0]["triples"]
            self.assertTrue(all(set(x) == {"predicate", "role", "span", "confidence"} for x in triples))
            self.assertIn({"role": "actor", "span": [0] + a0}, [{"role": x["role"], "span": x["span"]} for x in triples])
            self.assertIn({"role": "theme", "span": [0] + o0}, [{"role": x["role"], "span": x["span"]} for x in triples])
            self.assertNotIn(actor1, [x["span"][1:] if x["span"][0] == 1 else None for x in triples if x["role"] == "actor"])
            for x in triples:
                self.assertTrue(surface(turns, x["span"]))
                self.assertTrue(0.0 <= x["confidence"] <= 1.0)
        finally:
            td.cleanup()

    def test_03_explicit_current_spans_are_stable(self):
        turns = [{"speaker": "A", "text": "小周埋头读书。"}]
        sp = span_of(turns[0]["text"], "读")
        base = [
            {"predicate": [0] + sp, "role": "actor", "span": [0] + span_of(turns[0]["text"], "小周"), "confidence": 0.9},
            {"predicate": [0] + sp, "role": "theme", "span": [0] + span_of(turns[0]["text"], "书"), "confidence": 0.9},
        ]
        out, st = predict_dialogue(turns, base, self.model)
        self.assertEqual([(x["role"], x["span"]) for x in out], [("actor", [0] + span_of(turns[0]["text"], "小周")), ("theme", [0] + span_of(turns[0]["text"], "书"))])
        self.assertEqual(st["rejected"], 0)

    def test_04_no_antecedent_does_not_invent_history(self):
        turns = [{"speaker": "A", "text": "天都黑了。"}, {"speaker": "B", "text": "她还在写报告吗？"}]
        pred = span_of(turns[1]["text"], "写")
        base = [
            {"predicate": [1] + pred, "role": "actor", "span": [1] + span_of(turns[1]["text"], "她"), "confidence": 0.8},
            {"predicate": [1] + pred, "role": "theme", "span": [1] + span_of(turns[1]["text"], "报告"), "confidence": 0.8},
        ]
        out, st = predict_dialogue(turns, base, self.model)
        self.assertEqual(st["rejected"], 0)
        self.assertEqual(out[0]["span"], [1] + span_of(turns[1]["text"], "她"))

    def test_05_null_rejects_low_confidence_implausible_slot(self):
        turns = [{"speaker": "A", "text": "天气不错，我们出去走走吧。"}]
        base = [{"predicate": [0] + span_of(turns[0]["text"], "天气"), "role": "actor",
                 "span": [0] + span_of(turns[0]["text"], "我们"), "confidence": 0.02}]
        out, st = predict_dialogue(turns, base, self.model)
        self.assertEqual(out, [])
        self.assertEqual(st["rejected"], 1)

    def test_06_malformed_base_fallback_to_empty_not_invent(self):
        dialogues = [
            [{"speaker": "A", "text": "小周在图书馆看书。"}],
            [{"speaker": "A", "text": "小安把书放好。"}],
            [{"speaker": "A", "text": "天都黑了。"}],
        ]
        base_lines = (
            json.dumps({"triples": [{"predicate": [0, 5, 6], "role": "actor", "span": [0, 0, 2], "confidence": 0.9}]}, ensure_ascii=False) + "\n"
            + "{not valid json\n"
        )  # third line missing
        proc, rows, _folder, td = run_cli(dialogues, base_lines)
        try:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(len(rows), 3)
            self.assertEqual(len(rows[1]["triples"]), 0)
            self.assertEqual(len(rows[2]["triples"]), 0)
            self.assertTrue(all(isinstance(r.get("triples"), list) for r in rows))
        finally:
            td.cleanup()

    def test_07_refuses_overwrite_and_bad_input(self):
        turns = [{"speaker": "A", "text": "小周在图书馆看书。"}]
        proc, _rows, folder, td = run_cli([turns], "{\"triples\":[]}\n")
        try:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            again = subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE / "rerank.py"),
                                    "--input", str(folder / "in.jsonl"), "--base", str(folder / "base.jsonl"),
                                    "--output", str(folder / "out.jsonl")],
                                   cwd=str(S86), env=child_env(), capture_output=True, text=True, check=False)
            self.assertNotEqual(again.returncode, 0)
        finally:
            td.cleanup()
        bad = tempfile.TemporaryDirectory(prefix="selftest-bad-", dir=S86 / "tmp" / "causal86" / "selftest")
        try:
            folder = Path(bad.name)
            (folder / "in.jsonl").write_text('{"turns":[]}\n', encoding="utf-8")
            (folder / "base.jsonl").write_text("", encoding="utf-8")
            p = subprocess.run([sys.executable, "-B", "-X", "utf8", str(HERE / "rerank.py"),
                                "--input", str(folder / "in.jsonl"), "--base", str(folder / "base.jsonl"),
                                "--output", str(folder / "out.jsonl")],
                               cwd=str(S86), env=child_env(), capture_output=True, text=True, check=False)
            self.assertNotEqual(p.returncode, 0)
        finally:
            bad.cleanup()

    def test_08_non_bmp_utf16_offsets(self):
        turns = [{"speaker": "A", "text": "🌤️ 小周把书放好。"}]
        actor = [0] + span_of(turns[0]["text"], "小周")
        self.assertGreater(actor[1], 0)
        self.assertEqual(surface(turns, actor), "小周")
        base = [{"predicate": [0] + span_of(turns[0]["text"], "放"), "role": "actor", "span": actor, "confidence": 0.9}]
        out, _st = predict_dialogue(turns, base, self.model)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["span"], actor)
        self.assertEqual(slice_u16(turns[0]["text"], out[0]["span"][1], out[0]["span"][2]), "小周")

    def test_09_causal_no_future_leak(self):
        turns = [{"speaker": "A", "text": "小林把旧雨伞放在门边。"}, {"speaker": "B", "text": "他后来拿走了那把雨伞。"}, {"speaker": "A", "text": "第二天，小周把车钥匙留在了桌上。"}]
        base = [{"predicate": [1] + span_of(turns[1]["text"], "拿走"), "role": "actor",
                 "span": [1] + span_of(turns[1]["text"], "他"), "confidence": 0.6}]
        out1, _ = predict_dialogue(turns, base, self.model)
        changed = [dict(t) for t in turns]
        changed[2]["text"] = "完全不同的一轮：小美把旧雨伞收到柜子里，又看见了他。"
        changed_base = base + [{"predicate": [2, 8, 10], "role": "actor", "span": [2, 0, 2], "confidence": 0.7}]
        out2, _ = predict_dialogue(changed, changed_base, self.model)
        early1 = [x for x in out1 if x["predicate"][0] < 2]
        early2 = [x for x in out2 if x["predicate"][0] < 2]
        self.assertEqual(early1, early2)

    def test_10_runtime_is_gold_and_dev_free(self):
        for name in ("rerank.py", "causal_core.py"):
            text = (HERE / name).read_text(encoding="utf-8")
            for forbidden in ("independent86", "talkDev", "qaDev", "gold.jsonl", "HEART-R7-V66", "HEART-R7-V70", "llmlingua", "urllib", "requests"):
                self.assertNotIn(forbidden, text, f"{name} unexpectedly references {forbidden}")

    def test_11_deterministic_output(self):
        turns = [{"speaker": "A", "text": "小林把旧雨伞放在门边。"}, {"speaker": "B", "text": "他后来拿走了那把雨伞。"}]
        base = [{"predicate": [1] + span_of(turns[1]["text"], "拿走"), "role": "actor",
                 "span": [1] + span_of(turns[1]["text"], "他"), "confidence": 0.6}]
        base_text = json.dumps({"triples": base}, ensure_ascii=False) + "\n"
        p1, r1, _f1, td1 = run_cli([turns], base_text)
        p2, r2, _f2, td2 = run_cli([turns], base_text)
        try:
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertEqual(r1, r2)
        finally:
            td1.cleanup()
            td2.cleanup()

    def test_12_future_predicate_base_triple_cannot_leak_into_early_turn(self):
        turns = [
            {"speaker": "A", "text": "小纪刚从外面回来。"},
            {"speaker": "B", "text": "他带了什么东西？"},
            {"speaker": "A", "text": "小周把钥匙放在门边。"},
        ]
        slot1 = {
            "predicate": [1] + span_of(turns[1]["text"], "带"),
            "role": "actor",
            "span": [1] + span_of(turns[1]["text"], "他"),
            "confidence": 0.6,
        }
        future = {
            "predicate": [2] + span_of(turns[2]["text"], "放"),
            "role": "actor",
            "span": [0] + span_of(turns[0]["text"], "小纪"),
            "confidence": 0.99,
        }
        out_clean, st_clean = predict_dialogue(turns, [slot1], self.model)
        out_with_future, st_with_future = predict_dialogue(turns, [slot1, dict(future)], self.model)
        self.assertIsNotNone(st_clean["accept_probs"][0])
        self.assertEqual([x for x in out_clean if x["predicate"][0] == 1],
                         [x for x in out_with_future if x["predicate"][0] == 1])
        self.assertEqual(st_clean["accept_probs"][0], st_with_future["accept_probs"][0])
        self.assertEqual(len([x for x in out_clean if x["predicate"][0] <= 1]),
                         len([x for x in out_with_future if x["predicate"][0] <= 1]))
        # Early-slot candidate construction must not ingest the future-predicate triple.
        cands_early = build_candidates(turns, [slot1, future], slot1)
        leaked = [c for c in cands_early
                  if c["cand"]["span"] == future["span"] and c["cand"]["from_base"]
                  and c["cand"]["role_actor"] > 0]
        self.assertEqual(leaked, [])
        # Once the predicate turn is reached, the same prior span is a valid antecedent.
        late_hist = history_mentions(turns, [slot1, future], 2)
        allowed = [c for c in late_hist
                   if c["span"] == future["span"] and c["from_base"] and c["role_actor"] > 0]
        self.assertEqual(len(allowed), 1)

    def test_13_training_never_uses_unverified_base_cache(self):
        train_src = (HERE / "train_causal86.py").read_text(encoding="utf-8")
        self.assertNotIn("base_train.jsonl", train_src)
        self.assertNotIn("dev_base", train_src)
        self.assertIn("TemporaryDirectory", train_src)
        import importlib.util
        spec = importlib.util.spec_from_file_location("train_causal86_under_test", HERE / "train_causal86.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        dev = HERE / "dev"
        dev.mkdir(exist_ok=True)
        poison = dev / "base_train.jsonl"
        backup = poison.read_bytes() if poison.is_file() else None
        try:
            with poison.open("w", encoding="utf-8", newline="\n") as handle:
                for _ in range(334):
                    handle.write('{"triples":[]}\n')
            tmp = S86 / "tmp" / "causal86" / "selftest"
            tmp.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="cachetest-", dir=tmp) as td:
                inp = Path(td) / "small.jsonl"
                rows = [
                    {"turns": [{"speaker": "A", "text": "小周在图书馆看书。"}]},
                    {"turns": [{"speaker": "A", "text": "小林把旧雨伞放在门边。"}]},
                ]
                with inp.open("w", encoding="utf-8", newline="\n") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                got = mod.baseline_on_train(inp)
            self.assertEqual(len(got), 2)
            self.assertTrue(all(isinstance(x.get("triples"), list) for x in got))
        finally:
            if backup is None:
                poison.unlink(missing_ok=True)
            else:
                poison.write_bytes(backup)


if __name__ == "__main__":
    unittest.main(verbosity=2)
