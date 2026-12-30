"""Deterministic work budgets and output checks for the public facade."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result, validate_span
from s90_lanes.integration import analyze_dialogue, api, predict, project_decoded, views

from .test_api import P, SELF, THEME, TURNS, event, result
from .test_attribution38 import probes
from .test_history import dialogue


class SpanBudget(TestCase):
    def test_one_facade_check_per_distinct_span_without_sharing_mutable_lists(self):
        turns = dialogue("🌿我买了茶壶。", "我把它放在桌上。")
        raw = decode_dialogue(turns)
        row = raw["triples"][0]
        raw["argument_candidates"].extend(
            dict(row, predicate=tuple(row["predicate"]), span=tuple(row["span"]), status="candidate")
            for _ in range(50))
        expected = deepcopy(raw)
        for event in expected["events"]:
            event.update(memory_eligible=False, unresolved=event["status"] == "unknown")
        with patch.object(api.decoder, "decode_dialogue", return_value=raw) as backend, \
                patch.object(api, "validate_span", wraps=validate_span) as check:
            out = analyze_dialogue(turns)
        backend.assert_called_once_with(turns)
        self.assertFalse(out["diagnostics"]["errors"])
        self.assertEqual(validate_result(out, turns), out)
        for key in ("events", "entities", "candidates", "triples", "argument_candidates"):
            self.assertEqual(out[key], json.loads(json.dumps(expected[key])))
        checked = [tuple(c.args[0]) for c in check.call_args_list]
        self.assertIn(tuple(row["predicate"]), checked)
        self.assertIn(tuple(row["span"]), checked)
        self.assertEqual(len(checked), len(set(checked)))
        a, b = out["argument_candidates"][-2:]
        for field in ("predicate", "span"):
            self.assertIs(type(a[field]), list)
            self.assertIsNot(a[field], b[field])
            a[field][0] = 99
            self.assertEqual(b[field], out["triples"][0][field])

    def test_equal_numeric_values_cannot_reuse_a_valid_integer_span(self):
        turns = dialogue("🌿我买了茶壶。")
        raw = decode_dialogue(turns)
        for field, index, convert in (("predicate", 0, bool), ("span", 1, float)):
            broken = deepcopy(raw)
            duplicate = deepcopy(broken["triples"][0])
            span = duplicate[field]
            span[index] = convert(span[index])
            broken["argument_candidates"].append(duplicate)
            with self.subTest(field=field), patch.object(api.decoder, "decode_dialogue", return_value=broken):
                self.assertEqual(analyze_dialogue(turns)["diagnostics"]["errors"],
                                 {"s90_integrated": "ContractError"})
                with self.assertRaises(ContractError):
                    project_decoded(turns, broken)

    def test_same_offsets_in_other_turns_and_requests_require_new_evidence(self):
        turns = dialogue("我买了花瓶。", "我买了茶壶。")
        raw = decode_dialogue(turns)
        self.assertTrue(project_decoded(turns, raw)["events"])
        for index in (0, 1):
            changed = deepcopy(turns)
            changed[index]["text"] = "🌻买了花瓶。"
            with self.subTest(index=index), self.assertRaises(ContractError):
                project_decoded(changed, raw)

    def test_reporter_and_mention_keep_distinct_turns_without_granting_memory(self):
        turns = dialogue("🌿小许买了花瓶。", "🍃她说自己没买票。")
        raw = decode_dialogue(turns)
        original = deepcopy(raw)
        for result in (predict(turns), project_decoded(turns, raw)):
            claim = result["events"][-1]
            source, = claim["support"]["sources"]
            self.assertEqual(claim["source_span"], [0, 2, 4])
            self.assertEqual(source["antecedent"], [0, 2, 4])
            self.assertEqual(source["span"], [1, 2, 3])
            self.assertIs(claim["memory_eligible"], False)
        self.assertEqual(raw, original)


class ViewBudget(TestCase):
    def test_implicit_and_explicit_default_are_identical_without_personal_scans(self):
        turns = dialogue("🌿她的留言如下：\n我喜欢陶器。", "我买了茶壶。", "我把它放在桌上。")
        turns[0]["ignored"] = {"extra": []}
        before = deepcopy(turns)
        with patch.object(views, "report_ranges", wraps=views.report_ranges) as scan, \
                patch.object(api.decoder, "decode_dialogue", wraps=decode_dialogue) as backend:
            implicit = analyze_dialogue(turns)
            explicit = analyze_dialogue(turns, {"mode": "baseline"})
        self.assertEqual(backend.call_count, 2)
        self.assertEqual(turns, before)
        self.assertNotIn("ignored", backend.call_args.args[0][0])
        for out in (implicit, explicit):
            self.assertIs(type(out.pop("elapsed_ms")), float)
            self.assertTrue(out["events"])
            self.assertFalse(out["diagnostics"]["errors"])
            self.assertTrue(all(e["memory_eligible"] is False for e in out["events"]))
            self.assertFalse(out["consumer_views"]["life"]["events"])
            self.assertFalse(out["consumer_views"]["emotion"]["self_reports"])
            self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual(implicit, explicit)
        scan.assert_not_called()

    def test_only_needed_turns_are_scanned_including_a_historical_subject(self):
        text = "她的留言如下：\n我喜欢蓝莓。\n\n我喜欢橙子。"
        turns = dialogue(text, "无关内容。", "喜欢陶器。")
        reported, live = probes(text)
        current = event(predicate=[2, 0, 2], arguments=reported["arguments"])
        with patch.object(views, "report_ranges", wraps=views.report_ranges) as scan:
            output = views.consumer_views(result(current, live, reported), turns,
                                          self_speaker="A", threshold=.6)
        self.assertEqual(output["core"]["events"], [current, live, reported])
        self.assertEqual(output["life"]["events"], [live])
        self.assertEqual(output["emotion"]["self_reports"], [live])
        self.assertCountEqual([c.args[0] for c in scan.call_args_list], [text, turns[2]["text"]])

    def test_checked_historical_span_is_not_evidence_for_a_personal_grant(self):
        turns = dialogue("🌿小许买了花瓶。", "🍃我买了茶壶。", "我买了书。")
        raw = decode_dialogue(turns)
        witness, linked, local = raw["events"]
        owner = next(a["span"] for a in witness["arguments"] if a["role"] == "actor")
        linked.update(memory_eligible=True, unresolved=False, source_span=owner)
        local.update(memory_eligible=True, unresolved=False)
        raw["diagnostics"]["memory_eligible_events"] = 2
        with patch.object(api.decoder, "decode_dialogue", return_value=raw), \
                patch.object(views, "report_ranges", wraps=views.report_ranges) as scan:
            out = analyze_dialogue(turns, {"self_speaker": "A"})
        self.assertFalse(out["diagnostics"]["errors"])
        self.assertEqual(out["diagnostics"]["memory_eligible_events"], 1)
        self.assertEqual([e["memory_eligible"] for e in out["events"]], [False, False, True])
        self.assertEqual(out["events"][1]["source_span"], [0, 2, 4])
        self.assertEqual(out["consumer_views"]["core"]["events"][1]["source_span"], [0, 2, 4])
        self.assertEqual(out["consumer_views"]["life"]["events"], [local])
        scan.assert_called_once_with(turns[2]["text"])

    def test_repeated_fillers_are_settled_until_a_distinct_alternative_arrives(self):
        frame = event(memory_eligible=False)
        payload = result(frame)
        candidate = dict(predicate=P, confidence=.9, status="candidate")
        undecided = dict(candidate, predicate=[1, 1, 3])
        payload["candidates"] = [candidate, undecided]
        strong = dict(candidate, role="theme", span=THEME)
        weak = dict(strong, confidence=.1)
        payload["argument_candidates"] = [strong, weak, dict(strong, span=tuple(THEME))]
        attention = views.consumer_views(payload, TURNS, self_speaker="user", threshold=.6)["attention"]
        self.assertEqual(attention, dict(events=[], candidates=[undecided], argument_candidates=[weak]))
        payload["argument_candidates"].append(dict(strong, span=SELF))
        attention = views.consumer_views(payload, TURNS, self_speaker="user", threshold=.6)["attention"]
        self.assertEqual(attention["events"], [frame])
        self.assertEqual(attention["candidates"], [candidate, undecided])
        self.assertEqual(len(attention["argument_candidates"]), 4)
        with self.assertRaises(TypeError):
            attention["argument_candidates"][2]["span"][0] = 1

    def test_nested_metadata_stays_detached_and_read_only(self):
        frame = event(memory_eligible=False, evidence=(P, {"items": [1, 2, {"source": THEME}]}, []))
        payload = deepcopy(result(frame))
        snapshot = views.consumer_views(payload, TURNS, self_speaker="user", threshold=.6)
        frozen = snapshot["core"]["events"][0]
        self.assertIs(snapshot["emotion"]["events"][0], frozen)
        payload["events"][0]["evidence"][1]["items"][2]["source"].clear()
        self.assertEqual(frozen["evidence"], list(frame["evidence"]))
        with self.assertRaises(TypeError):
            frozen["evidence"][1]["items"][2]["source"].clear()
        with self.assertRaises(TypeError):
            frozen["evidence"][1]["items"][2]["source"] = []
