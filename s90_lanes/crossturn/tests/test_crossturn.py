from __future__ import annotations

import json
from pathlib import Path
import unittest

from s90_integrated.schema import validate_span
from s90_lanes.crossturn.api import CrossTurnTracker, resolve, resolve_single_focus


DATA = Path(__file__).resolve().parents[1] / "data" / "dialogues.json"


def utf16_offsets(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    return offsets


def find_span(turn: int, text: str, needle: str, occurrence: int = 0) -> list[int]:
    start = -1
    cursor = 0
    for _ in range(occurrence + 1):
        start = text.find(needle, cursor)
        if start < 0:
            raise AssertionError(f"cannot find {needle!r} in turn {turn}: {text!r}")
        cursor = start + len(needle)
    offsets = utf16_offsets(text)
    return [turn, offsets[start], offsets[start + len(needle)]]


def materialise(row: dict) -> tuple[list[dict], list[dict]]:
    turns = row["turns"]
    events = []
    for spec in row["events"]:
        turn = int(spec["turn"])
        text = turns[turn]["text"]
        predicate = find_span(turn, text, spec["predicate"], int(spec.get("predicate_occurrence", 0)))
        arguments = []
        for role, value in spec.get("arguments", {}).items():
            if isinstance(value, dict) and value.get("zero"):
                arguments.append({"role": role, "zero": True})
                continue
            if isinstance(value, dict):
                mention = value["text"]
                occurrence = int(value.get("occurrence", 0))
            else:
                mention = value
                occurrence = 0
            arguments.append({"role": role, "span": find_span(turn, text, mention, occurrence)})
        events.append({"id": spec["id"], "predicate": predicate, "arguments": arguments})
    return turns, events


class CrossTurnTests(unittest.TestCase):
    def test_deictic_aliases_are_local_to_exact_speaker(self):
        turns = [{"speaker": speaker, "text": "🎈我来了。"} for speaker in ("One", "one", "One")]
        events = [{"predicate": [index, 3, 4], "roles": {"actor": [index, 2, 3]}}
                  for index in range(len(turns))]
        output = resolve(turns, events)
        for entity in output["entities"]:
            self.assertEqual({turns[span[0]]["speaker"] for span in entity["mentions"]}, {entity["speaker"]})
        for index, event in enumerate(output["events"]):
            actor = event["arguments"][0]
            self.assertEqual(actor["bound_entity"], "person:speaker:" + turns[index]["speaker"])
            self.assertEqual(actor["span"], [index, 2, 3])

    def test_group_addressee_and_quoted_self_are_unresolved(self):
        turns = [{"speaker": "one", "text": "好。"}, {"speaker": "two", "text": "嗯。"},
                 {"speaker": "three", "text": "你走吧。"}, {"speaker": "one", "text": "他说：“我走。”"}]
        events = [{"predicate": [2, 1, 2], "roles": {"actor": [2, 0, 1]}},
                  {"predicate": [3, 5, 6], "roles": {"actor": [3, 4, 5]}}]
        output = resolve(turns, events)
        for event in output["events"]:
            self.assertTrue(event["arguments"][0]["unresolved"])
            self.assertFalse(event["memory_eligible"])
        self.assertFalse(any(entity["mentions"] for entity in output["entities"]))

    def test_controls_require_same_speaker_and_active_topic(self):
        turns = [{"speaker": "one", "text": "我订票。"}, {"speaker": "two", "text": "取消。"},
                 {"speaker": "one", "text": "他说：“撤销。”"}, {"speaker": "one", "text": "换个话题，取消。"}]
        events = [{"id": "ticket", "predicate": [0, 1, 2]}]
        self.assertEqual(resolve(turns, events)["revisions"], [])
        turns.extend([{"speaker": "one", "text": "说回车票，撤销。"}, {"speaker": "two", "text": "我走了。"},
                      {"speaker": "two", "text": "我到了。"}])
        events.extend([{"predicate": [5, 1, 2]}, {"predicate": [6, 1, 2]}])
        result = resolve(turns, events, max_events=2)
        self.assertNotIn("ticket", [event["id"] for event in result["events"]])
        self.assertEqual(result["revisions"][0]["predicate"], [0, 1, 2])
        self.assertEqual(result["revisions"][0]["span"], [4, 0, 8])
        self.assertEqual(result["segments"], [0, 0, 0, 4, 0, 0, 0])

    def test_fifty_switches_bound_state_and_do_not_authorize_seeds(self):
        tracker = CrossTurnTracker(max_events=4, max_entities=5, max_mentions=3)
        for index in range(50):
            frame = {"status": "candidate", "predicate": [index, 4, 5], "roles": {"actor": [index, 3, 4]}}
            tracker.feed(index, str(index % 8), "对了，我走。", [frame])
            self.assertLessEqual(tracker.snapshot()["diagnostics"]["topic_stack_depth"], 4)
            self.assertLessEqual(len(tracker.events), 4)
            self.assertLessEqual(len(tracker.entities), 5)
            self.assertFalse(any(event["memory_eligible"] for event in tracker.events))
            self.assertTrue(all(len(entity["mentions"]) <= 3 for entity in tracker.entities))

    @classmethod
    def setUpClass(cls):
        cls.rows = json.loads(DATA.read_text(encoding="utf-8"))
        cls.materialised = {row["id"]: materialise(row) for row in cls.rows}

    def test_dataset_has_fifty_dialogues_and_required_coverage(self):
        self.assertGreaterEqual(len(self.rows), 50)
        labels = {row["label"] for row in self.rows}
        self.assertTrue({"object_pronoun", "alias", "zero_anaphora", "topic_switch", "interference",
                         "correction", "cancel", "reported", "hypothetical"} <= labels)

    def test_all_materialised_spans_are_original_utf16_spans(self):
        for row in self.rows:
            turns, events = self.materialised[row["id"]]
            for event in events:
                validate_span(event["predicate"], turns)
                for argument in event["arguments"]:
                    if "span" in argument:
                        validate_span(argument["span"], turns)

    def test_multihypothesis_resolves_gold_bindings_better_than_single_focus(self):
        expected_total = 0
        multi_hits = 0
        baseline_hits = 0
        for row in self.rows:
            if not row.get("expected_bindings"):
                continue
            turns, events = self.materialised[row["id"]]
            multi = resolve(turns, events)
            baseline = resolve_single_focus(turns, events)
            by_id = {event["id"]: event for event in multi["events"]}
            base_by_id = {event["id"]: event for event in baseline["events"]}
            input_by_id = {event["id"]: event for event in events}
            for expected in row["expected_bindings"]:
                expected_total += 1
                event_id, role = expected["event"], expected["role"]
                target_event, target_role = expected["to"].split(":", 1)
                target_span = next(argument["span"] for argument in input_by_id[target_event]["arguments"]
                                    if argument["role"] == target_role)
                output_arg = next(argument for argument in by_id[event_id]["arguments"] if argument["role"] == role)
                baseline_arg = next((argument for argument in base_by_id[event_id]["arguments"]
                                     if argument["role"] == role), None)
                multi_hits += int(output_arg["span"] == target_span)
                baseline_hits += int(baseline_arg is not None and baseline_arg["span"] == target_span)
        self.assertGreaterEqual(expected_total, 20)
        self.assertGreaterEqual(multi_hits / expected_total, 0.90)
        self.assertLess(baseline_hits, multi_hits)

    def test_correction_and_cancel_propagate_without_resurrecting_old_events(self):
        for row in self.rows:
            if row["label"] not in {"correction", "cancel"}:
                continue
            turns, events = self.materialised[row["id"]]
            result = resolve(turns, events)
            by_id = {event["id"]: event for event in result["events"]}
            for event_id, status in row.get("expected_status", {}).items():
                self.assertEqual(by_id[event_id]["status"], status, row["id"])
                if status in {"rejected", "not_asserted"}:
                    self.assertFalse(by_id[event_id]["memory_eligible"], row["id"])
            for revision in row.get("expected_revision", []):
                self.assertEqual(by_id[revision["event"]]["revision_of"], revision["of"])

    def test_reported_and_hypothetical_experience_is_not_personal_memory(self):
        for row in self.rows:
            if row["label"] not in {"reported", "hypothetical"}:
                continue
            turns, events = self.materialised[row["id"]]
            result = resolve(turns, events)
            event = result["events"][0]
            self.assertEqual(event["source"], row["expected_source"][event["id"]])
            self.assertFalse(event["memory_eligible"])

    def test_online_feed_matches_batch_and_keeps_multiple_active_events(self):
        row = next(item for item in self.rows if item["id"] == "interference-01")
        turns, events = self.materialised[row["id"]]
        tracker = CrossTurnTracker(max_events=4)
        by_turn = {}
        for event in events:
            by_turn.setdefault(event["predicate"][0], []).append(event)
        for turn_idx, turn in enumerate(turns):
            tracker.feed(turn_idx, turn["speaker"], turn["text"], by_turn.get(turn_idx))
        batch = resolve(turns, events)
        self.assertEqual([event["id"] for event in tracker.events], [event["id"] for event in batch["events"]])
        self.assertGreaterEqual(tracker.snapshot()["diagnostics"]["active_events"], 2)
        self.assertGreaterEqual(tracker.snapshot()["diagnostics"]["bindings"], 1)

    def test_finite_candidate_pools_evict_old_state(self):
        tracker = CrossTurnTracker(max_events=3, max_entities=4)
        for turn_idx in range(8):
            text = ["我叫小王。", "我叫小李。", "我叫小赵。", "我叫小周。",
                    "我叫小陈。", "我叫小吴。", "我叫小何。", "我叫小孙。"][turn_idx]
            predicate = [turn_idx, 0, 1]
            tracker.feed(turn_idx, "u", text, [{"id": f"e{turn_idx}", "predicate": predicate,
                                                 "arguments": [{"role": "actor", "span": [turn_idx, 0, 1]}]}])
        diagnostics = tracker.snapshot()["diagnostics"]
        self.assertLessEqual(len(tracker.events), 3)
        self.assertLessEqual(len(tracker.entities), 4)
        self.assertGreater(diagnostics["event_evictions"], 0)
        self.assertGreater(diagnostics["entity_evictions"], 0)

    def test_emoji_span_and_unknown_question_are_safe(self):
        turns = [{"speaker": "u", "text": "🎈我买了花瓶。"}, {"speaker": "a", "text": "它在哪？"}]
        events = [
            {"id": "e0", "predicate": [0, 5, 6], "arguments": [{"role": "actor", "span": [0, 2, 3]},
                                                                       {"role": "theme", "span": [0, 5, 7]}]},
            {"id": "e1", "predicate": [1, 3, 4], "arguments": [{"role": "theme", "span": [1, 0, 1]}]},
        ]
        result = resolve(turns, events)
        self.assertEqual(result["events"][1]["arguments"][0]["span"], [0, 5, 7])
        self.assertEqual(result["events"][1]["status"], "unknown")


if __name__ == "__main__":
    unittest.main()
