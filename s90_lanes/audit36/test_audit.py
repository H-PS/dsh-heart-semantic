"""Unit tests for deterministic audit JSON and public summary."""
from __future__ import annotations

import json
import unittest

from .audit import build_report
from .api import summary


class AuditContractTests(unittest.TestCase):
    def test_report_is_valid_json_and_repeatable_without_running_tests(self):
        first = build_report(run_tests=False)
        second = build_report(run_tests=False)
        encoded = json.dumps(first, ensure_ascii=False, sort_keys=True)
        self.assertEqual(first, second)
        self.assertEqual(json.loads(encoded), first)
        self.assertEqual(first["schema"], "s90.audit36.v1")
        self.assertEqual(len(first["tasks"]), 36)
        self.assertEqual(first["tests"], [])

    def test_summary_has_all_status_buckets_and_gaps(self):
        result = summary()
        self.assertEqual(result["total"], 36)
        self.assertEqual(set(result["status_counts"]), {"PASS", "PARTIAL", "GAP", "NOT_RUN"})
        self.assertEqual(sum(result["status_counts"].values()), 36)
        self.assertTrue(result["gaps"])
        self.assertTrue(all(item["status"] != "PASS" for item in result["gaps"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
