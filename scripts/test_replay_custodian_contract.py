"""Only synthetic protocol and resource checks, no independent acceptance."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_custodian_contract as replay


class ReplayTests(TestCase):
    def test_short_long_and_empty_in_one_panel(self):
        rows = replay.panel()
        self.assertEqual([len(r["turns"]) for r in rows], [2, 20, 50])
        self.assertEqual([len(r["gold"]["events"]) for r in rows], [1, 1, 0])
        event = rows[1]["gold"]["events"][0]
        self.assertEqual((event["roles"]["theme"][0], event["predicate"][0]), (0, 19))

    def test_real_cli_recount_and_drift(self):
        doc = replay.execute()
        replay.compare(doc, doc)
        self.assertEqual(doc["independent_acceptance"], "NOT_RUN")
        self.assertEqual(doc["counts"]["turns"], 72)
        self.assertEqual(doc["counts"]["long"], 2)
        for field, value in (("independent_acceptance", "PASS"), ("manifest_sha256", "0"*64)):
            with self.assertRaises(ValueError):
                replay.compare(dict(doc, **{field: value}), doc)
        for field, value in (("predictor_calls", True), ("cpu_total_ms", -1),
                             ("peak_rss_bytes", 2**33), ("predictions_sha256", "0"*64)):
            changed = deepcopy(doc)
            changed["arms"][0][field] = value
            with self.assertRaises(ValueError):
                replay.compare(changed, doc)
