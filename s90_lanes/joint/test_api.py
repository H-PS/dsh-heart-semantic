from __future__ import annotations

import json
from pathlib import Path
import unittest

from s90_integrated.schema import SCHEMA, validate_span

from .api import decode


DATA = Path(__file__).with_name("data") / "scenarios.jsonl"


def u16_span(text: str, needle: str, occurrence: int = 0, turn: int = 0) -> list[int]:
    start = -1
    for _ in range(occurrence + 1):
        start = text.index(needle, start + 1)
    before = text[:start]
    value = text[start:start + len(needle)]
    return [turn, len(before.encode("utf-16-le")) // 2,
            len((before + value).encode("utf-16-le")) // 2]


def run_one(row: dict, predicate_spec: dict) -> tuple[dict, list[int]]:
    predicate_turn = predicate_spec["turn"]
    predicate_text = row["turns"][predicate_turn]["text"]
    predicate = u16_span(predicate_text, predicate_spec["needle"], turn=predicate_turn)
    arguments = []
    for spec in predicate_spec.get("arguments", []):
        text = row["turns"][spec["turn"]]["text"]
        arguments.append({
            "predicate": predicate,
            "role": spec["role"],
            "span": u16_span(text, spec["needle"], turn=spec["turn"]),
            "confidence": 0.88,
        })
    result = decode(row["turns"], [{"predicate": predicate, "confidence": 0.92}], arguments)
    event = next(item for item in result["events"] if item["predicate"] == predicate)
    return event, result


class JointApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_dataset_has_at_least_sixty_multiturn_or_single_turn_scenarios(self):
        self.assertGreaterEqual(len(self.rows), 60)
        self.assertTrue(all(len(row["turns"]) > 1 for row in self.rows))
        self.assertEqual(len({row["id"] for row in self.rows}), len(self.rows))

    def test_dataset_covers_all_required_factuality_families(self):
        ids = {row["id"].split("_")[0] for row in self.rows}
        for family in ("neg", "report", "hyp", "plan", "imp", "fact", "multi"):
            self.assertIn(family, ids)

    def test_result_has_frozen_top_level_contract(self):
        row = self.rows[0]
        event, result = run_one(row, row["predicates"][0])
        self.assertEqual(result["schema"], SCHEMA)
        self.assertEqual(set(("schema", "events", "candidates", "argument_candidates", "entities", "triples", "diagnostics")), set(result))
        self.assertIn("provenance", event)
        self.assertIn("roles", event)
        self.assertIn("arguments", event)

    def test_utf16_span_survives_emoji_prefix(self):
        turns = [{"speaker": "A", "text": "🎈小明买了花。"}]
        predicate = u16_span(turns[0]["text"], "买")
        result = decode(turns, [{"predicate": predicate, "confidence": 0.9}], [])
        self.assertEqual(result["events"][0]["predicate"], predicate)
        self.assertEqual(validate_span(predicate, turns), predicate)
        self.assertEqual(_event_roles(result["events"][0]), set())

    def test_asserted_fact_is_memory_eligible(self):
        event, _ = run_one(next(row for row in self.rows if row["id"] == "fact_01"), {"turn": 0, "needle": "买", "arguments": [{"turn": 0, "role": "actor", "needle": "小明"}, {"turn": 0, "role": "theme", "needle": "花"}]})
        self.assertEqual(event["factuality"], "asserted")
        self.assertEqual(event["status"], "asserted")
        self.assertTrue(event["memory_eligible"])
        self.assertFalse(event["unresolved"])

    def test_negation_blocks_memory(self):
        row = next(row for row in self.rows if row["id"] == "neg_01")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "not_asserted")
        self.assertFalse(event["memory_eligible"])
        self.assertEqual(event["status"], "not_asserted")

    def test_double_negation_resolves_to_asserted(self):
        for row_id in ("neg_05", "neg_07"):
            row = next(row for row in self.rows if row["id"] == row_id)
            event, _ = run_one(row, row["predicates"][0])
            self.assertEqual(event["factuality"], "asserted")
            self.assertTrue(event["memory_eligible"])

    def test_rhetorical_question_is_not_asserted(self):
        row = next(row for row in self.rows if row["id"] == "neg_06")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "not_asserted")
        self.assertEqual(event["attribution"]["reason"], "rhetorical_negation")

    def test_reported_speech_is_unknown_and_not_memory_eligible(self):
        row = next(row for row in self.rows if row["id"] == "report_01")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "unknown")
        self.assertEqual(event["source"], "quoted_other")
        self.assertFalse(event["memory_eligible"])

    def test_plain_say_true_is_not_reporting(self):
        row = next(row for row in self.rows if row["id"] == "report_05")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "asserted")
        self.assertEqual(event["source"], "speaker")

    def test_discourse_say_candidate_is_rejected_as_event(self):
        text = "说真的，小明买了花。"
        predicate = u16_span(text, "说")
        result = decode([{"speaker": "A", "text": text}], [{"predicate": predicate, "confidence": 0.95}], [])
        self.assertEqual(result["events"], [])
        self.assertEqual(result["candidates"][0]["status"], "candidate")
        self.assertLess(result["candidates"][0]["confidence"], 0.2)

    def test_generic_person_said_marker_is_reporting(self):
        row = next(row for row in self.rows if row["id"] == "multi_06")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "unknown")
        self.assertEqual(event["source"], "reported_other")

    def test_hypothesis_is_possible_and_unresolved(self):
        row = next(row for row in self.rows if row["id"] == "hyp_01")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "possible")
        self.assertTrue(event["unresolved"])
        self.assertFalse(event["memory_eligible"])

    def test_plan_is_possible_not_a_past_fact(self):
        row = next(row for row in self.rows if row["id"] == "plan_01")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "possible")
        self.assertEqual(event["status"], "unknown")
        self.assertFalse(event["memory_eligible"])

    def test_imperative_is_not_asserted(self):
        row = next(row for row in self.rows if row["id"] == "imp_01")
        event, _ = run_one(row, row["predicates"][0])
        self.assertEqual(event["factuality"], "not_asserted")
        self.assertEqual(event["attribution"]["reason"], "imperative")
        self.assertFalse(event["memory_eligible"])

    def test_recipient_is_preferred_for_transfer_predicate(self):
        text = "小明把礼物送给小红。"
        predicate = u16_span(text, "送给")
        args = [
            {"predicate": predicate, "role": "theme", "span": u16_span(text, "礼物"), "confidence": 0.74},
            {"predicate": predicate, "role": "recipient", "span": u16_span(text, "小红"), "confidence": 0.74},
            {"predicate": predicate, "role": "location", "span": u16_span(text, "小红"), "confidence": 0.99},
        ]
        result = decode([{"speaker": "A", "text": text}], [{"predicate": predicate, "confidence": 0.9}], args)
        roles = _event_roles(result["events"][0])
        self.assertIn("recipient", roles)
        self.assertNotIn(("location", tuple(u16_span(text, "小红"))), _event_role_spans(result["events"][0]))

    def test_argument_support_boosts_predicate_candidate_confidence(self):
        text = "小明送给小红礼物。"
        predicate = u16_span(text, "送给")
        args = [
            {"predicate": predicate, "role": "actor", "span": u16_span(text, "小明"), "confidence": 0.9},
            {"predicate": predicate, "role": "recipient", "span": u16_span(text, "小红"), "confidence": 0.9},
        ]
        result = decode([{"speaker": "A", "text": text}], [{"predicate": predicate, "confidence": 0.6}], args)
        self.assertGreater(result["candidates"][0]["confidence"], 0.6)
        self.assertEqual(result["diagnostics"]["joint_candidate_boosts"][0]["reason"], "argument_role_support")

    def test_same_span_same_role_is_deduplicated(self):
        text = "小明买了花。"
        predicate = u16_span(text, "买")
        span = u16_span(text, "花")
        args = [{"predicate": predicate, "role": "theme", "span": span, "confidence": 0.6}, {"predicate": predicate, "role": "theme", "span": span, "confidence": 0.9}]
        result = decode([{"speaker": "A", "text": text}], [{"predicate": predicate, "confidence": 0.9}], args)
        themes = [item for item in result["events"][0]["arguments"] if item["role"] == "theme" and item["span"] == span]
        self.assertEqual(len(themes), 1)
        self.assertEqual(len(result["triples"]), len(result["events"][0]["arguments"]))

    def test_time_location_competition_marks_frame_unresolved(self):
        text = "小明去北京和上海。"
        predicate = u16_span(text, "去")
        args = [
            {"predicate": predicate, "role": "actor", "span": u16_span(text, "小明"), "confidence": 0.8},
            {"predicate": predicate, "role": "location", "span": u16_span(text, "北京"), "confidence": 0.8},
            {"predicate": predicate, "role": "location", "span": u16_span(text, "上海"), "confidence": 0.79},
        ]
        result = decode([{"speaker": "A", "text": text}], [{"predicate": predicate, "confidence": 0.9}], args)
        self.assertTrue(result["events"][0]["unresolved"])
        self.assertTrue(result["diagnostics"]["role_conflicts"])
        self.assertIn("location", result["diagnostics"]["role_conflicts"][0]["roles"])

    def test_low_confidence_stays_in_candidate_pool(self):
        text = "小明买花。"
        predicate = u16_span(text, "买")
        result = decode([{"speaker": "A", "text": text}], [{"predicate": predicate, "confidence": 0.2}], [])
        self.assertEqual(result["events"], [])
        self.assertEqual(len(result["candidates"]), 1)
        self.assertEqual(result["candidates"][0]["status"], "candidate")
        self.assertEqual(result["diagnostics"]["candidate_only_count"], 1)

    def test_empty_inputs_use_local_proposals_without_invalid_spans(self):
        turns = [{"speaker": "A", "text": "🎈小明买了花。"}]
        result = decode(turns, [], [])
        self.assertTrue(result["candidates"])
        self.assertTrue(all(len(item["predicate"]) == 3 for item in result["candidates"]))
        self.assertTrue(all(item["predicate"][1] >= 2 for item in result["candidates"]))

    def test_cross_turn_argument_is_retained(self):
        row = next(row for row in self.rows if row["id"] == "multi_01")
        event, result = run_one(row, row["predicates"][0])
        self.assertIn("recipient", _event_roles(event))
        actor = next(item for item in event["arguments"] if item["role"] == "actor")
        self.assertEqual(actor["span"][0], 0)
        self.assertEqual(result["diagnostics"]["accepted_events"], 1)

    def test_context_trusted_speaker_keeps_asserted_memory(self):
        text = "医生买了药。"
        predicate = u16_span(text, "买")
        args = [{"predicate": predicate, "role": "actor", "span": u16_span(text, "医生"), "confidence": 0.8}, {"predicate": predicate, "role": "theme", "span": u16_span(text, "药"), "confidence": 0.8}]
        result = decode([{"speaker": "doctor", "text": text}], [{"predicate": predicate, "confidence": 0.9}], args, {"trusted_speakers": ["doctor"]})
        self.assertEqual(result["events"][0]["source"], "trusted_speaker")
        self.assertTrue(result["events"][0]["memory_eligible"])

    def test_provenance_is_present_on_events_arguments_and_triples(self):
        row = self.rows[40]
        event, result = run_one(row, row["predicates"][0])
        self.assertEqual(event["provenance"]["route"], "s90_lanes.joint")
        self.assertTrue(all("provenance" in item for item in event["arguments"]))
        self.assertTrue(all("provenance" in item for item in result["triples"]))

    def test_no_duplicate_semantic_output(self):
        for row in self.rows[:16]:
            event, result = run_one(row, row["predicates"][0])
            keys = [(tuple(item["span"]), item["role"]) for item in event["arguments"]]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(len(keys), len(result["triples"]))

    def test_required_event_fields_have_allowed_values(self):
        for row in self.rows[16:32]:
            event, _ = run_one(row, row["predicates"][0])
            self.assertIn(event["factuality"], {"asserted", "possible", "not_asserted", "unknown"})
            self.assertIn(event["status"], {"asserted", "possible", "not_asserted", "unknown"})
            self.assertIsInstance(event["memory_eligible"], bool)
            self.assertIsInstance(event["unresolved"], bool)

    def test_candidate_provenance_is_separate_from_event_commitment(self):
        row = next(row for row in self.rows if row["id"] == "neg_01")
        event, result = run_one(row, row["predicates"][0])
        self.assertEqual(result["candidates"][0]["status"], "candidate")
        self.assertNotEqual(result["candidates"][0]["status"], event["status"])
        self.assertEqual(result["argument_candidates"][0]["status"], "candidate")


def _event_roles(event: dict) -> set[str]:
    return {item["role"] for item in event.get("arguments", [])}


def _event_role_spans(event: dict) -> set[tuple[str, tuple[int, int, int]]]:
    return {(item["role"], tuple(item["span"])) for item in event.get("arguments", [])}


if __name__ == "__main__":
    unittest.main()
