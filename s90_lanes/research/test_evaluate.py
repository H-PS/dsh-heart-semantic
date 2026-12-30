from __future__ import annotations

import unittest

from .api import EModel
from .core import load_records, materialize_gold
from .evaluate import latency, run, split_records, summarize


class EvaluationTests(unittest.TestCase):
    def test_folds_and_transfer_disjointness(self):
        records = load_records()
        splits = list(split_records(records, "grouped"))
        self.assertEqual(len(splits), 4)
        self.assertEqual(len({row["id"] for _, test in splits for row in test}), 48)
        for train, test in splits + list(split_records(records, "transfer")):
            self.assertFalse({row["id"] for row in train} & {row["id"] for row in test})
            self.assertFalse({turn["text"] for row in train for turn in row["turns"]} &
                             {turn["text"] for row in test for turn in row["turns"]})
            for row in test:
                self.assertGreaterEqual(len(row["turns"]), 2)
                self.assertEqual(len(materialize_gold(row)), len(row["events"]))

    def test_missing_event_is_not_dropped_from_status_denominator(self):
        row = load_records()[2]
        empty = {"candidates": [], "events": [], "argument_candidates": []}
        metrics = summarize([(row, empty, empty, set())])
        self.assertEqual(metrics["status"]["quotation"], {"hits": 0, "gold": 1, "accuracy": 0.0})
        self.assertEqual(metrics["status"]["negation"]["gold"], 1)
        self.assertEqual(metrics["status"]["factuality"]["gold"], 2)
        self.assertIsNone(metrics["status"]["hypothesis"]["accuracy"])
        self.assertIsNone(metrics["history_role"]["precision"])
        self.assertEqual(metrics["role_misses"]["no_predicate"], 4)

    def test_oracle_is_separate_and_false_positives_break_dialogue_match(self):
        row = load_records()[0]
        result = EModel().fit([row]).decode(row["turns"])
        output = {**result, "events": result["events"] + [{"predicate": [0, 2, 4], "arguments": []}]}
        metrics = summarize([(row, output, {"argument_candidates": []}, set())])
        self.assertEqual(metrics["complete_event"]["recall"], 1)
        self.assertEqual(metrics["complete_event"]["precision"], 2 / 3)
        self.assertEqual(metrics["exact_dialogues"], 0)
        self.assertEqual(metrics["history_role"]["hits"], 2)
        self.assertEqual(metrics["oracle_role_pool"]["hits"], 0)

    def test_grouped_counts_and_history_ablation(self):
        result = run("E", "grouped", False)
        self.assertEqual(result["samples"], 48)
        self.assertEqual(result["candidates"]["gold"], 109)
        self.assertEqual(result["semantic_role"]["gold"], 240)
        self.assertEqual(result["history_role"]["gold"], 28)
        self.assertEqual(result["history_role"]["predicted"], 0)
        self.assertEqual(sum(result["role_misses"].values()) + result["semantic_role"]["hits"], 240)

    def test_nearest_rank_tail(self):
        self.assertEqual(latency(range(1, 13))["p95"], 12)
        self.assertEqual(latency([5, 2, 7])["p50"], 5)
