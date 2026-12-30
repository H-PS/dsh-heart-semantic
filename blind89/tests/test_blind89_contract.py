#!/usr/bin/env python3
"""Contract and isolation tests for the frozen S89 blind sets."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import re
import sys
import unicodedata
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
SCORE_PATH = PROJECT / "audit85" / "score85.py"
LICENSE_SHA = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
OASST_SHA = "286a6e9a5a413b3272ae9c0b5a20d327983dea1c24342ae28cb244a6da65185c"
CROSSWOZ_SHA = "b81f6a0845011bb4593d21dd58e2d76af4dd5d52e300ecc68cb8dee17ccc3cf8"


def load_score85():
    spec = importlib.util.spec_from_file_location("blind89_score85", SCORE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def load_jsonl(name: str) -> list[dict]:
    path = ROOT / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def turn_hashes(rows: list[dict]) -> set[str]:
    values = set()
    for row in rows:
        for turn in row["turns"]:
            text = normalized(turn["text"])
            values.add(hashlib.sha256(text.encode("utf-8")).hexdigest())
    return values


def dialogue_hashes(rows: list[dict]) -> set[str]:
    values = set()
    for row in rows:
        joined = "\n".join(normalized(turn["text"]) for turn in row["turns"])
        values.add(hashlib.sha256(joined.encode("utf-8")).hexdigest())
    return values


class Blind89ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.score = load_score85()
        cls.daily_input = load_jsonl("daily.input.jsonl")
        cls.daily_gold = load_jsonl("daily.gold.jsonl")
        cls.public_input = load_jsonl("public.input.jsonl")
        cls.public_gold = load_jsonl("public.gold.jsonl")
        cls.daily_prov = json.loads((ROOT / "provenance.json").read_text(encoding="utf-8"))
        cls.isolation = json.loads((ROOT / "ISOLATION.json").read_text(encoding="utf-8"))

    def test_required_deliverables_exist(self):
        required = {
            "daily.input.jsonl", "daily.gold.jsonl", "public.input.jsonl",
            "public.gold.jsonl", "annotations.json", "provenance.json",
            "ISOLATION.json", "ISOLATION.md", "SOURCES.md", "REPORT.md",
            "FREEZE-SHA256.txt", "README.md",
            "LICENSE-OASST1-Apache-2.0.txt", "LICENSE-CrossWOZ-Apache-2.0.txt",
        }
        missing = sorted(name for name in required if not (ROOT / name).is_file())
        self.assertEqual(missing, [])

    def test_daily_scale_shape_and_required_coverage(self):
        self.assertGreaterEqual(len(self.daily_input), 12)
        self.assertEqual(len(self.daily_input), len(self.daily_gold))
        for dialogue in self.daily_input:
            self.assertGreaterEqual(len(dialogue["turns"]), 6)
        self.score.validate_input(self.daily_input)
        self.score.validate_gold(self.daily_gold, self.daily_input)
        ids = [g["dialogue_id"] for g in self.daily_gold]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(g["domain"] == "chat" for g in self.daily_gold))
        tag_union = {tag for g in self.daily_gold for tag in g["tags"]}
        for required in {
            "synthetic_original", "clear", "difficult", "alias",
            "cross_turn_object", "pronoun_reference", "topic_switch",
            "no_event_turn", "quoted_negation", "ambiguous_refusal",
        }:
            self.assertIn(required, tag_union)
        self.assertTrue(any(not g["triples"] for g in self.daily_gold))
        self.assertTrue(any(
            t["span"][0] < t["predicate"][0]
            for g in self.daily_gold for t in g["triples"]
        ))

    def test_public_scale_sources_and_contract(self):
        self.assertGreaterEqual(len(self.public_input), 8)
        self.assertEqual(len(self.public_input), len(self.public_gold))
        for dialogue in self.public_input:
            self.assertGreaterEqual(len(dialogue["turns"]), 6)
        self.score.validate_input(self.public_input)
        self.score.validate_gold(self.public_gold, self.public_input)
        self.assertTrue(all(g["domain"] in ("chat", "task") for g in self.public_gold))
        ids = [g["dialogue_id"] for g in self.public_gold]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(ids)
        public_rows = [p for p in self.daily_prov["public"] if p["split"] == "public"]
        self.assertEqual(len(public_rows), len(self.public_input))
        self.assertEqual({p["source"] for p in public_rows}, {"OASST1", "CrossWOZ"})
        self.assertEqual(len({p["source"] for p in public_rows}), 2)
        for p in public_rows:
            self.assertEqual(p["license"], "Apache-2.0")
            self.assertIn("original_id", p)
            self.assertTrue(p["original_id"])
            self.assertEqual(len(p["family_key"]), 64)
        self.assertEqual(
            sorted(p["dialogue_id"] for p in public_rows),
            sorted(ids),
        )

    def test_daily_and_public_are_distinct(self):
        dt = turn_hashes(self.daily_input)
        pt = turn_hashes(self.public_input)
        dd = dialogue_hashes(self.daily_input)
        pd = dialogue_hashes(self.public_input)
        self.assertEqual(dt & pt, set())
        self.assertEqual(dd & pd, set())
        self.assertEqual(len(dt), sum(len(d["turns"]) for d in self.daily_input))
        self.assertEqual(len(pt), sum(len(d["turns"]) for d in self.public_input))

    def test_freeze_manifest_matches_all_listed_files(self):
        lines = (ROOT / "FREEZE-SHA256.txt").read_text(encoding="utf-8").splitlines()
        self.assertTrue(lines)
        pins = {}
        for line in lines:
            match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
            self.assertIsNotNone(match, line)
            pins[match.group(2)] = match.group(1)
        required = {
            "daily.input.jsonl", "daily.gold.jsonl", "public.input.jsonl",
            "public.gold.jsonl", "annotations.json", "provenance.json",
            "ISOLATION.json", "SOURCES.md", "REPORT.md", "README.md",
        }
        self.assertTrue(required <= set(pins))
        for rel, expected in pins.items():
            path = (ROOT / rel).resolve()
            self.assertTrue(path.is_relative_to(ROOT))
            self.assertEqual(sha256_file(path), expected, rel)

    def test_annotation_provenance_and_synthetic_label(self):
        annotations = json.loads((ROOT / "annotations.json").read_text(encoding="utf-8"))
        self.assertEqual(len(annotations["daily"]), len(self.daily_input))
        self.assertEqual(len(annotations["public"]), len(self.public_input))
        for record in annotations["daily"]:
            self.assertTrue(record["original_synthetic"])
            self.assertIn("原创压力测试", record["style_note"])
            self.assertNotIn("real", record["style_note"].lower())
        self.assertTrue(all(p["synthetic"] for p in self.daily_prov["daily"]))
        self.assertTrue(all(p["synthetic_original_stress_test"] for p in self.daily_prov["daily"]))
        self.assertTrue(all(not p["synthetic"] for p in self.daily_prov["public"]))

    def test_score85_oracle_perfect_and_empty_safe(self):
        for inputs, golds in ((self.daily_input, self.daily_gold), (self.public_input, self.public_gold)):
            empty = [{"triples": []} for _ in inputs]
            result_empty = self.score.score_dataset(inputs, golds, empty)
            self.assertTrue(result_empty["contract"]["valid"])
            self.assertEqual(result_empty["overall"]["pred_triples"], 0)
            self.assertEqual(result_empty["overall"]["tp"], 0)
            oracle = [
                {"triples": [
                    {"predicate": t["predicate"], "role": t["role"],
                     "span": t["span"], "confidence": 1.0}
                    for t in gold["triples"]
                ]}
                for gold in golds
            ]
            result = self.score.score_dataset(inputs, golds, oracle)
            self.assertTrue(result["contract"]["valid"])
            self.assertEqual(result["overall"]["triple_metrics"]["f1"], 1.0)
            self.assertEqual(result["overall"]["complete_event"]["f1"], 1.0)
            for bucket in result["by_domain"].values():
                if bucket["gold_triples"]:
                    self.assertEqual(bucket["triple_metrics"]["f1"], 1.0)
                    self.assertEqual(bucket["complete_event"]["f1"], 1.0)

    def test_score85_enforces_complete_event_and_no_future_roles(self):
        good_input = copy.deepcopy(self.daily_input[0])
        good_gold = copy.deepcopy(self.daily_gold[0])
        first_triple = next(t for g in self.daily_gold if g["triples"] for t in g["triples"])
        incomplete = {
            "dialogue_id": "x", "domain": "chat", "tags": [],
            "triples": [{"predicate": first_triple["predicate"],
                         "role": first_triple["role"], "span": first_triple["span"]}],
        }
        with self.assertRaises(self.score.ContractError) as ctx:
            self.score.validate_gold([incomplete], [good_input])
        self.assertEqual(ctx.exception.code, "gold_incomplete_event")
        future = copy.deepcopy(good_gold)
        turn0 = future["triples"][0]["predicate"][0]
        self.assertGreaterEqual(len(good_input["turns"]), 2)
        future["triples"].append({
            "predicate": [0, 0, 1], "role": "actor", "span": [1, 0, 1],
        })
        with self.assertRaises(self.score.ContractError) as ctx:
            self.score.validate_gold([future], [good_input])
        self.assertIn(ctx.exception.code, ("gold_incomplete_event", "gold_future_role_span"))

    def test_isolation_evidence_has_zero_overlap(self):
        self.assertGreaterEqual(self.isolation["old_input_scan"]["files_scanned"], 4)
        self.assertGreater(self.isolation["old_input_scan"]["unique_turn_hashes"], 100)
        paths = [p.replace("\\", "/") for p in self.isolation["old_input_scan"]["files"]]
        self.assertTrue(any(p.endswith("blind88/history.input.jsonl") for p in paths))
        self.assertTrue(any(p.endswith("blind88/control.input.jsonl") for p in paths))
        self.assertTrue(any(p.endswith("S89-Local/tmp/split/input.jsonl") for p in paths))
        for split in ("daily", "public"):
            result = self.isolation["new_vs_old"][split]
            self.assertEqual(result["turn_hash_intersection"], 0)
            self.assertEqual(result["dialogue_hash_intersection"], 0)
            self.assertEqual(result["original_id_intersection"], 0)
        self.assertGreater(self.isolation["new_vs_old"]["public"]["new_unique_families"], 0)
        self.assertGreater(self.isolation["new_vs_old"]["public"]["old_family_count"], 0)

    def test_source_and_license_hashes_are_pinned(self):
        pins = self.daily_prov["source_files"]
        self.assertEqual(pins["OASST1"]["sha256"], OASST_SHA)
        self.assertEqual(pins["CrossWOZ"]["sha256"], CROSSWOZ_SHA)
        for name in ("LICENSE-OASST1-Apache-2.0.txt", "LICENSE-CrossWOZ-Apache-2.0.txt"):
            self.assertEqual(sha256_file(ROOT / name), LICENSE_SHA)
        for source, pin in pins.items():
            self.assertEqual(sha256_file(Path(pin["path"])), pin["sha256"], source)

    def test_freeze_docs_do_not_embed_raw_dialogues(self):
        for doc in ("SOURCES.md", "ISOLATION.md", "REPORT.md", "README.md"):
            body = (ROOT / doc).read_text(encoding="utf-8")
            for row in self.public_input[:4]:
                longest = max((t["text"] for t in row["turns"]), key=len)
                self.assertNotIn(longest, body, doc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
