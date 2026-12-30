import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from s90_lanes.integration.scripts.quality_audit import audit
from s90_lanes.integration.tests.test_api import lanes


class AuditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.file = self.root / "case.py"

    def test_static_only_on_findings_no_value_disclosure(self):
        # Non-executable snippets, synthetic placeholder values only.
        marker = "synthetic-example"
        self.file.write_text(
            "from requests import post as send_request\n"
            "base = 'https://api.' + 'openai.com'\n"
            "send_request(f'{base}/v1')\n"
            "import requests as rq\n"
            "rq.request('POST', url='https://api.pirten.example/')\n"
            f"password = '{marker}'\n"
            f"auth_token = '{marker}'\n"
            "def f(turns):\n"
            "    for row in turns:\n"
            "        row['text'] = row['text'].strip()\n"
            "    turns.clear()\n", encoding="utf-8")
        probe = Mock()
        r = audit(self.root, probe)
        probe.assert_not_called()
        self.assertFalse(r["ok"])
        self.assertNotIn(marker, json.dumps(r))
        self.assertEqual([m["line"] for m in r["findings"]], [3, 5, 6, 7, 10, 11])
        self.assertEqual({m["rule"] for m in r["findings"]},
                         {"external_llm_endpoint", "turn_mutation", "hardcoded_credential"})
        self.assertEqual(r["input_preservation"]["status"], "NOT_RUN")

    def test_clean_and_dynamic_mutation(self):
        self.file.write_text("import os\npassword = os.getenv('DB_PASSWORD')\n", encoding="utf-8")
        self.assertTrue(audit(self.root)["ok"])

        def change(turns, config=None):
            turns[0]["meta"]["ids"].append(2)
            return {"diagnostics": {"selected": "joint"}}

        r = audit(self.root, change)
        self.assertFalse(r["ok"])
        self.assertEqual(r["input_preservation"]["reason"], "input_changed")
        self.assertEqual(audit(self.root, Mock(side_effect=RuntimeError()))["input_preservation"]["reason"],
                         "probe_error")

    def test_bad_sources_and_imports(self):
        self.assertFalse(audit(self.root)["ok"])
        self.file.write_text("def broken(", encoding="utf-8")
        self.assertEqual(audit(self.root)["findings"][0]["rule"], "unscannable_python")
        self.file.write_text("import openai as client\n", encoding="utf-8")
        self.assertEqual(audit(self.root)["findings"][0]["rule"], "llm_sdk")

    def test_fallback_does_not_hide_isolated_mutation(self):
        self.file.write_text("value = 1\n", encoding="utf-8")

        def faulty_stage(turns):
            turns[0]["text"] = "changed"
            raise ValueError("fixture failure")

        with lanes(predicate=("predict_candidates", faulty_stage)):
            report = audit(self.root)
        self.assertFalse(report["ok"])
        self.assertEqual(report["input_preservation"]["reason"], "stage_input_changed")
        self.assertNotIn("fixture failure", json.dumps(report))

    def test_aliases_are_local_to_each_function(self):
        self.file.write_text(
            "def inspect_turns(turns):\n"
            "    for row in turns:\n"
            "        print(len(row))\n"
            "def create_row():\n"
            "    row = {}\n"
            "    row['size'] = 0\n", encoding="utf-8")
        self.assertTrue(audit(self.root)["ok"])

    def test_enumerated_aliases_defaults_and_split_imports(self):
        self.file.write_text(
            "from google import genai as client\n"
            "def parse(turns, password='synthetic-example', *, auth_token='synthetic-example'):\n"
            "    for index, item in enumerate(turns):\n"
            "        item['text'] = item['text'].lower()\n", encoding="utf-8")
        report = audit(self.root)
        self.assertEqual([(item["line"], item["rule"]) for item in report["findings"]],
                         [(1, "llm_sdk"), (2, "hardcoded_credential"), (4, "turn_mutation")])
        self.assertEqual(report["input_preservation"]["status"], "NOT_RUN")

    def test_cli_is_json_even_when_rejecting_static_findings(self):
        self.file.write_text("def broken(:\n", encoding="utf-8")
        process = subprocess.run([sys.executable, "-B", "-m", "s90_lanes.integration.scripts.quality_audit",
                                  "--root", self.root], capture_output=True, text=True,
                                 cwd=Path(__file__).resolve().parents[3])
        self.assertEqual(process.returncode, 1)
        self.assertEqual(process.stderr, "")
        self.assertEqual(json.loads(process.stdout)["findings"][0]["rule"], "unscannable_python")

    def test_only_test_mutations_are_informational(self):
        folder = self.root / "tests"
        folder.mkdir()
        path = folder / "test_fault.py"
        path.write_text("turns.clear()\n", encoding="utf-8")
        r = audit(self.root)
        self.assertTrue(r["ok"])
        self.assertEqual(len(r["test_mutations"]), 1)
        path.write_text("import anthropic\n", encoding="utf-8")
        self.assertFalse(audit(self.root)["ok"])
