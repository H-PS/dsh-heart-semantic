from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from attribution87.annotate import analyze_text


class U16Span(list):
    def __hash__(self) -> int:
        return hash(tuple(self))

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return tuple(value) if isinstance(key, slice) else value


def u16_span(text: str, needle: str, occurrence: int = 0) -> U16Span:
    starts = []
    at = 0
    while True:
        at = text.find(needle, at)
        if at < 0:
            break
        starts.append(at)
        at += 1
    cp = starts[occurrence]
    start = len(text[:cp].encode("utf-16-le")) // 2
    end = start + len(needle.encode("utf-16-le")) // 2
    return U16Span([0, start, end])


def ann(text: str, predicates: list[str]) -> dict[tuple[int, int], dict]:
    spans = [u16_span(text, p) for p in predicates]
    result = analyze_text(text, spans)
    return {(x["predicate"][1], x["predicate"][2]): x for x in result}


class SemanticCounterexamples(unittest.TestCase):
    def test_substrings_are_not_cues(self):
        for text, target in [
            ("小周非常喜欢这部电影。", "喜欢"),
            ("他未来会来。", "来"),
            ("这个问题的答案很简单。", "简单"),
        ]:
            with self.subTest(text=text):
                got = ann(text, [target])[u16_span(text, target)[1:]]
                self.assertEqual(got["polarity"], "affirmed")
                self.assertEqual(got["modality"], "factual")
                self.assertEqual(got["source"], "speaker")
                self.assertEqual(got["factual_commitment"], "asserted")

    def test_negation_does_not_cross_contrast_clause(self):
        text = "他没有吃饭，但把雨伞带走了。"
        got = ann(text, ["吃饭", "带走"])
        self.assertEqual(got[u16_span(text, "吃饭")[1:]]["polarity"], "negated")
        other = got[u16_span(text, "带走")[1:]]
        self.assertEqual(other["polarity"], "affirmed")
        self.assertEqual(other["modality"], "factual")

    def test_negation_coordination_and_uncertain_followup(self):
        text = "他没有吃饭也没有喝水。"
        got = ann(text, ["吃饭", "喝水"])
        self.assertEqual([x["polarity"] for x in got.values()], ["negated", "negated"])
        text2 = "他没有吃饭就睡觉了。"
        got2 = ann(text2, ["吃饭", "睡觉"])
        self.assertEqual(got2[u16_span(text2, "吃饭")[1:]]["polarity"], "negated")
        self.assertEqual(got2[u16_span(text2, "睡觉")[1:]]["polarity"], "unknown")

    def test_conditional_scope_and_sentence_reset(self):
        text = "如果明天不下雨，我们就去公园。今天天气很好。"
        got = ann(text, ["下雨", "去", "好"])
        rain = got[u16_span(text, "下雨")[1:]]
        go = got[u16_span(text, "去")[1:]]
        good = got[u16_span(text, "好")[1:]]
        self.assertEqual((rain["polarity"], rain["modality"]), ("negated", "hypothetical"))
        self.assertEqual((go["polarity"], go["modality"]), ("affirmed", "hypothetical"))
        self.assertEqual((good["polarity"], good["modality"]), ("affirmed", "factual"))

    def test_modal_controller_vs_noun_plan(self):
        text = "他计划明天去上海。"
        got = ann(text, ["计划", "去"])
        self.assertEqual(got[u16_span(text, "计划")[1:]]["modality"], "factual")
        self.assertEqual(got[u16_span(text, "去")[1:]]["modality"], "hypothetical")
        text2 = "这个计划很好。"
        got2 = ann(text2, ["计划"])[u16_span(text2, "计划")[1:]]
        self.assertEqual(got2["modality"], "factual")

    def test_reported_complement_and_quotation(self):
        text = "小王说他不喜欢喝茶。"
        got = ann(text, ["说", "喜欢", "喝"])
        self.assertEqual((got[u16_span(text, "说")[1:]]["modality"], got[u16_span(text, "说")[1:]]["source"]), ("factual", "speaker"))
        for p in ("喜欢", "喝"):
            item = got[u16_span(text, p)[1:]]
            self.assertEqual((item["polarity"], item["modality"], item["source"]), ("negated", "reported", "reported_other"))

        text2 = "据说小李已经离开了。"
        leave = ann(text2, ["离开"])[u16_span(text2, "离开")[1:]]
        self.assertEqual((leave["modality"], leave["source"]), ("reported", "reported_other"))

        text3 = "小王说：“我没吃饭。”"
        got3 = ann(text3, ["说", "吃"])
        self.assertEqual((got3[u16_span(text3, "说")[1:]]["modality"], got3[u16_span(text3, "说")[1:]]["source"]), ("factual", "speaker"))
        quoted = got3[u16_span(text3, "吃")[1:]]
        self.assertEqual((quoted["polarity"], quoted["modality"], quoted["source"]), ("negated", "reported", "quoted_other"))

    def test_completed_speech_does_not_leak(self):
        text = "他说完就离开了房间。"
        got = ann(text, ["说", "离开"])
        self.assertEqual(got[u16_span(text, "离开")[1:]]["source"], "speaker")
        self.assertEqual(got[u16_span(text, "离开")[1:]]["modality"], "factual")

    def test_negated_report_contradicts_scope_and_abstains(self):
        text = "他没有说他去了北京。"
        got = ann(text, ["说", "去"])
        say = got[u16_span(text, "说")[1:]]
        go = got[u16_span(text, "去")[1:]]
        self.assertEqual((say["polarity"], say["modality"], say["source"]), ("negated", "factual", "speaker"))
        self.assertEqual(go["polarity"], "affirmed")
        self.assertEqual((go["modality"], go["source"]), ("unknown", "unknown"))

    def test_unbalanced_quote_abstains(self):
        text = "他说：“我没吃饭。"
        got = ann(text, ["说", "吃"])
        eat = got[u16_span(text, "吃")[1:]]
        self.assertEqual(eat["modality"], "unknown")
        self.assertEqual(eat["source"], "unknown")

    def test_ambiguous_negation_and_double_negation_abstain(self):
        for text, target in [
            ("他无法完成这项任务。", "完成"),
            ("他并非没有吃饭。", "吃饭"),
        ]:
            with self.subTest(text=text):
                item = ann(text, [target])[u16_span(text, target)[1:]]
                self.assertEqual(item["polarity"], "unknown")
                self.assertEqual(item["factual_commitment"], "unknown")
        text = "他未必会来。"
        item = ann(text, ["来"])[u16_span(text, "来")[1:]]
        self.assertEqual(item["polarity"], "unknown")
        self.assertEqual(item["modality"], "hypothetical")
        self.assertEqual(item["factual_commitment"], "unknown")

    def test_mixed_substring_protection_keeps_real_cue(self):
        text = "他非常不喜欢这部电影。"
        item = ann(text, ["喜欢"])[u16_span(text, "喜欢")[1:]]
        self.assertEqual((item["polarity"], item["modality"], item["source"]), ("negated", "factual", "speaker"))

    def test_report_scope_after_content_comma_abstains(self):
        text = "小王说他不喜欢喝茶，但第二天去了北京。"
        item = ann(text, ["去"])[u16_span(text, "去")[1:]]
        self.assertEqual(item["polarity"], "affirmed")
        self.assertEqual((item["modality"], item["source"]), ("unknown", "unknown"))
        self.assertEqual(item["factual_commitment"], "unknown")


class ContractTests(unittest.TestCase):
    def setUp(self):
        folder = ROOT / "tmp" / "attribution"
        folder.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix="case_", dir=folder)
        self.dir = Path(self.tmp.name)
        self.script = ROOT / "attribution87" / "annotate.py"

    def tearDown(self):
        self.tmp.cleanup()

    def write_jsonl(self, name: str, rows: list[dict]) -> Path:
        p = self.dir / name
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n")
        return p

    def run_cli(self, inp: Path, pred: Path, out: Path):
        return subprocess.run([sys.executable, "-B", str(self.script), "--input", str(inp), "--predictions", str(pred), "--output", str(out)], capture_output=True, text=True, encoding="utf-8")

    def test_cli_utf16_emoji_preserves_predicate_and_roles_file(self):
        text = "😀他不太喜欢开会。"
        span = u16_span(text, "喜欢")
        inp = self.write_jsonl("in.jsonl", [{"turns": [{"speaker": "A", "text": text}]}])
        row = {"triples": [{"predicate": span, "role": "actor", "span": [0, 2, 5], "confidence": 0.7}, {"predicate": span, "role": "theme", "span": [0, 7, 9], "confidence": 0.6}]}
        pred_raw = "".join(json.dumps(row, ensure_ascii=False) + "\n")
        pred = self.dir / "pred.jsonl"
        pred.write_text(pred_raw, encoding="utf-8", newline="\n")
        out = self.dir / "new_sidecar.jsonl"
        cp = self.run_cli(inp, pred, out)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        got = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(got["schema"], "heart.attribution87.v1")
        self.assertEqual(len(got["annotations"]), 1)
        a = got["annotations"][0]
        self.assertEqual(a["predicate"], span)
        self.assertEqual((a["polarity"], a["modality"], a["source"]), ("negated", "factual", "speaker"))
        self.assertNotIn("role", a)
        self.assertEqual(pred.read_text(encoding="utf-8"), pred_raw)

    def test_utf16_bounds_and_surrogate_split_rejected_without_output(self):
        text = "😀吃饭"
        inp = self.write_jsonl("in.jsonl", [{"turns": [{"speaker": "A", "text": text}]}])
        for bad in ([0, 0, 9], [0, 1, 4], [0, 3, 2], [0, 2, True], [0, "2", 4]):
            with self.subTest(bad=bad):
                pred = self.write_jsonl("pred.jsonl", [{"triples": [{"predicate": bad, "role": "actor", "span": [0, 0, 1]}] }])
                out = self.dir / f"bad_{abs(hash(str(bad)))}.jsonl"
                cp = self.run_cli(inp, pred, out)
                self.assertNotEqual(cp.returncode, 0)
                self.assertFalse(out.exists())

    def test_same_path_and_existing_output_rejected(self):
        inp = self.write_jsonl("in.jsonl", [{"turns": [{"speaker": "A", "text": "我吃饭。"}]}])
        pred = self.write_jsonl("pred.jsonl", [{"triples": [{"predicate": [0, 1, 3], "role": "actor", "span": [0, 0, 1]}] }])
        before_in, before_pred = inp.read_bytes(), pred.read_bytes()
        cases = [(inp, inp), (inp, pred), (inp, self.dir / "IN.JSONL")]
        for i, (x, out) in enumerate(cases):
            cp = self.run_cli(inp, pred, out)
            self.assertNotEqual(cp.returncode, 0, f"case {i}")
        existing = self.dir / "exists.jsonl"
        existing.write_text("sentinel", encoding="utf-8")
        cp = self.run_cli(inp, pred, existing)
        self.assertNotEqual(cp.returncode, 0)
        self.assertEqual(existing.read_text(encoding="utf-8"), "sentinel")
        self.assertEqual(inp.read_bytes(), before_in)
        self.assertEqual(pred.read_bytes(), before_pred)

    def test_line_count_mismatch_and_malformed_rejected(self):
        inp = self.write_jsonl("in.jsonl", [{"turns": [{"speaker": "A", "text": "我吃饭。"}]}] * 2)
        pred = self.write_jsonl("pred.jsonl", [{"triples": []}])
        out = self.dir / "out.jsonl"
        cp = self.run_cli(inp, pred, out)
        self.assertNotEqual(cp.returncode, 0)
        self.assertFalse(out.exists())

    def test_bad_json_blank_non_utf8_and_missing_schema_rejected(self):
        good_in = self.write_jsonl("good_in.jsonl", [{"turns": [{"speaker": "A", "text": "我吃饭。"}]}])
        good_pred = self.write_jsonl("good_pred.jsonl", [{"triples": []}])
        bad_json = self.dir / "bad.jsonl"
        bad_json.write_text("{not-json}\n", encoding="utf-8")
        blank = self.dir / "blank.jsonl"
        blank.write_text("\n", encoding="utf-8")
        non_utf8 = self.dir / "non_utf8.jsonl"
        non_utf8.write_bytes(b"\xff\xfe\n")
        missing_schema = self.write_jsonl("missing.jsonl", [{"unexpected": []}])
        cases = [(bad_json, good_pred), (good_in, bad_json), (blank, good_pred), (good_in, blank),
                 (non_utf8, good_pred), (good_in, non_utf8), (missing_schema, good_pred), (good_in, missing_schema)]
        for i, (inp, pred) in enumerate(cases):
            with self.subTest(case=i):
                out = self.dir / f"reject_{i}.jsonl"
                cp = self.run_cli(inp, pred, out)
                self.assertNotEqual(cp.returncode, 0)
                self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
