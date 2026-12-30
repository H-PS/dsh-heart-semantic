import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

DIALOGUE = [{"speaker": "user", "text": "  🍋我喜欢喝茶。\n"}]


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)

    def run_cli(self, *args, data=None):
        return subprocess.run([sys.executable, "-B", "-m", "s90_lanes.integration.cli", *args],
                              input=data, capture_output=True, text=True, encoding="utf-8",
                              cwd=Path(__file__).resolve().parents[3])

    def test_json_and_stdout(self):
        path = self.path / "对话.json"
        text = json.dumps({"turns": DIALOGUE}, ensure_ascii=False)
        path.write_text(text, encoding="utf-8-sig")
        proc = self.run_cli(path)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        r = json.loads(proc.stdout)
        self.assertEqual(r["schema"], "heart.semantic.v1")
        self.assertIn("consumer_views", r)
        self.assertEqual(path.read_text(encoding="utf-8-sig"), text)

    def test_stdin_array_and_batch(self):
        r = self.run_cli("-", data=json.dumps(DIALOGUE))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("events", json.loads(r.stdout))
        r = self.run_cli("-", data=json.dumps([DIALOGUE, {"turns": DIALOGUE}]))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(len(json.loads(r.stdout)), 2)

    def test_jsonl_to_file(self):
        path, out = self.path / "in.jsonl", self.path / "out.jsonl"
        path.write_text(json.dumps(DIALOGUE) + "\n\n" + json.dumps({"turns": DIALOGUE}), encoding="utf-8")
        proc = self.run_cli(path, "--out", out)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, "")
        docs = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0]["events"], docs[1]["events"])

    def test_mode_is_exposed_without_changing_input(self):
        payload = json.dumps(DIALOGUE, ensure_ascii=False)
        proc = self.run_cli("-", "--mode", "shadow", data=payload)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertEqual(result["diagnostics"]["route_mode"], "shadow")
        self.assertEqual(result["diagnostics"]["selected"], "s90_integrated")

    def test_no_partial_file_or_overwrite_of_input(self):
        path, out = self.path / "in.jsonl", self.path / "out.jsonl"
        path.write_text(json.dumps(DIALOGUE) + "\n{", encoding="utf-8")
        out.write_text("prior", encoding="utf-8")
        proc = self.run_cli(path, "--out", out)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("line 2", proc.stderr)
        self.assertEqual(out.read_text(encoding="utf-8"), "prior")
        self.assertEqual(set(self.path.iterdir()), {path, out})
        self.assertNotEqual(self.run_cli(path, "--out", path).returncode, 0)
        for payload in ("", "[]", "{}"):
            self.assertNotEqual(self.run_cli("-", "--jsonl", data=payload).returncode, 0)
