"""The projection consumes one complete decoder result, without a second inference."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration import history, predict, project_decoded, proposition
from s90_lanes.joint.api import decode as decode_joint
from .test_history import dialogue, slots


class DecodedProjection(TestCase):
    def test_shared_role_keeps_separate_status_for_a_later_denial(self):
        turns = dialogue("🌿我买了花瓶。", "我没买花瓶。")
        raw = decode_dialogue(turns, route="external_b")
        first, denial = raw["events"]
        # A decoder may reuse the same object for two mentions of one referent.
        shared = next(a for a in first["arguments"] if a["role"] == "theme")
        denial["arguments"] = [a for a in denial["arguments"] if a["role"] != "theme"] + [shared]
        raw["triples"] = [dict(a, predicate=e["predicate"]) for e in raw["events"] for a in e["arguments"]]
        before = deepcopy(raw)
        expected = project_decoded(turns, json.loads(json.dumps(raw)))
        result = project_decoded(turns, raw)
        self.assertEqual(raw, before)
        self.assertEqual([e["status"] for e in result["events"]], ["asserted", "not_asserted"])
        for event in result["events"]:
            self.assertTrue(all(arg["status"] == event["status"] for arg in event["arguments"]))
        self.assertEqual(result, expected)
        check_projection(project(result))

    def test_malformed_projection_fields_fail_before_source_or_history_processing(self):
        turns = dialogue("🍃我买了茶。")
        raw = decode_dialogue(turns, route="external_b")
        for field in ("route", "confidence", "lemma", "kind", "revision_provenance", "factuality"):
            broken = deepcopy(raw)
            event, = broken["events"]
            if field == "route":
                broken["diagnostics"].pop("route")
                broken["provenance"] = ["external_b"]
            elif field == "confidence":
                event["arguments"][0].pop(field)
            else:
                event[field] = ["invalid"]
            snapshot = deepcopy(broken)
            with self.subTest(field=field), patch.object(proposition, "_project", wraps=proposition._project) as run:
                with self.assertRaises(ContractError):
                    project_decoded(turns, broken)
                run.assert_not_called()
                self.assertEqual(broken, snapshot)

    def test_provenance_can_supply_a_missing_route_but_blank_routes_are_invalid(self):
        turns = dialogue("🌿我买了茶。")
        raw = decode_dialogue(turns, route="external_b")
        route = raw["diagnostics"].pop("route")
        raw["provenance"] = {"route": route}
        self.assertEqual(project_decoded(turns, raw)["diagnostics"]["upstream_route"], route)
        raw["provenance"]["route"] = "  "
        with self.assertRaises(ContractError):
            project_decoded(turns, raw)

    def test_b_equivalence_without_invoking_a_decoder_or_mutating_the_source(self):
        turns = dialogue("我买了茶壶。", "说错了，是🍵杯。", "我把它放在桌上。", "小陈说：“我没买花。”")
        raw = decode_dialogue(turns, route="external_b")
        original = deepcopy(raw)
        before = deepcopy(turns)
        expected = predict(turns)
        with patch.object(proposition, "decode_dialogue", side_effect=AssertionError("second inference")), \
             patch.object(history, "decode_dialogue", side_effect=AssertionError("second inference")):
            result = project_decoded(turns, raw)
        self.assertEqual(turns, before)
        self.assertEqual(raw, original)
        self.assertEqual(project(result), project(expected))
        self.assertEqual(result["diagnostics"]["history"], expected["diagnostics"]["history"])
        self.assertEqual(result["diagnostics"]["upstream_route"], "external_b")
        for before_event, projected in zip(raw["events"], result["events"], strict=True):
            self.assertNotIn("unresolved", before_event)
            self.assertNotIn("unresolved", projected["upstream"])
        self.assertEqual(slots(result, 2)["theme"], [1, 5, 8])
        self.assertEqual(result["events"][-1]["source_span"], [3, 0, 2])
        result["candidates"].clear()
        self.assertEqual(raw, original)

    def test_engine_projection_preserves_provenance_but_not_prior_memory_grants(self):
        turns = dialogue("小陈说：", "我买了花瓶。", "我又买了茶。")
        upstream = decode_dialogue(turns, route="s90-engine-modal")
        # The engine's read-only consumer views reject deepcopy.
        original = json.dumps(upstream, sort_keys=True)
        self.assertTrue(upstream["events"][1]["memory_eligible"])
        out = project_decoded(turns, upstream)
        self.assertEqual(json.dumps(upstream, sort_keys=True), original)
        self.assertEqual(out["candidates"], upstream["candidates"])
        self.assertEqual(out["diagnostics"]["upstream_route"], "s90-engine-modal")
        self.assertEqual(out["diagnostics"]["upstream"], upstream["diagnostics"])
        self.assertEqual(out["diagnostics"]["mode"], "candidate")
        self.assertNotIn("consumer_views", out)
        self.assertNotIn("engine_version", out)
        self.assertFalse(any(e["memory_eligible"] for e in out["events"]))
        for e, raw in zip(out["events"], upstream["events"], strict=True):
            self.assertEqual(e["predicate"], raw["predicate"])
            self.assertEqual(e["upstream_provenance"], raw["provenance"])
            self.assertEqual(e["provenance"]["artifact"], "s90-engine-modal")
        claim, live = out["events"][1:]
        self.assertEqual((claim["source_span"], claim["status"]), ([0, 0, 2], "not_asserted"))
        self.assertEqual((live["source"], live["status"]), ("speaker", "asserted"))
        check_projection(project(out))
        validate_result(out, turns)

    def test_causal_order_is_independent_of_decoder_event_order(self):
        turns = dialogue("🎈小陈买了花瓶。", "他说自己感冒了。")
        raw = decode_dialogue(turns, route="s90-engine-modal")
        raw["events"].reverse()
        order = [e["predicate"] for e in raw["events"]]
        out = project_decoded(turns, raw)
        self.assertEqual([e["predicate"] for e in out["events"]], order)
        self.assertEqual(slots(out, 1)["experiencer"], [0, 2, 4])
        self.assertEqual(out["events"][0]["source_span"], [0, 2, 4])
        check_projection(project(out))

    def test_confirmed_cancellation_and_retraction_survive_reinterpreting_the_original_clause(self):
        for statement, edit, stance in (("我明天去北京。", "取消。", "cancelled"),
                                         ("我买了花瓶。", "我撤回上一句。", "withdrawn")):
            turns = dialogue(statement, edit)
            raw = decode_dialogue(turns, route="s90-engine-modal")
            revision = raw["events"][0]["revision_provenance"]
            self.assertTrue(revision["confirmed"])
            event = project_decoded(turns, raw)["events"][0]
            self.assertEqual(event["status"], "not_asserted")
            self.assertEqual(event["factuality"], "not_asserted")
            self.assertEqual(event["support"]["stance"], stance)
            self.assertEqual(event["support"]["evidence"]["revision"], [revision["span"]])
            self.assertFalse(event["negated"])
            self.assertTrue(all(a["status"] == event["status"] for a in event["arguments"]))

    def test_native_joint_compatibility_fields_and_empty_decisions(self):
        for line in ("他说：“我买了花。”", "嗯。"):
            turns = dialogue(line)
            raw = decode_joint(turns, None, None)
            self.assertEqual(bool(raw["events"]), line != "嗯。")
            out = project_decoded(turns, raw)
            self.assertEqual(out["diagnostics"]["upstream_route"], raw["diagnostics"]["route"])
            self.assertEqual(len(out["events"]), len(raw["events"]))
            self.assertTrue(all("roles" not in e for e in out["events"]))
            check_projection(project(out))

    def test_missing_aspect_labels_are_reconstructed_only_from_matching_source_spans(self):
        turns = dialogue("🌿我买了花瓶。", "我明天去北京。")
        raw = decode_dialogue(turns, route="s90-engine-modal")
        expected = project_decoded(turns, raw)
        first, second = raw["events"]
        self.assertEqual(first["attribution"]["cues"].pop("aspect"), "perfective")
        self.assertEqual(second["attribution"].pop("cues")["aspect"], "prospective")
        before = json.dumps(raw, sort_keys=True)
        out = project_decoded(turns, raw)
        self.assertEqual(json.dumps(raw, sort_keys=True), before)
        self.assertEqual(out["diagnostics"]["recovered_aspects"], [first["predicate"], second["predicate"]])
        self.assertNotIn("recovered_aspects", expected["diagnostics"])
        self.assertEqual([e["upstream"]["attribution"]["cues"]["aspect"] for e in out["events"]],
                         ["perfective", "prospective"])
        self.assertEqual(project(out), project(expected))
        self.assertEqual(out["candidates"], raw["candidates"])
        self.assertFalse(any(e["memory_eligible"] for e in out["events"]))
        check_projection(project(out))

    def test_missing_label_cannot_excuse_bad_evidence_or_override_an_explicit_label(self):
        turns = dialogue("🌿我买了花瓶。", "我明天去北京。")
        raw = decode_dialogue(turns, route="s90-engine-modal")
        claim = raw["events"][0]["attribution"]
        original = claim["evidence"]["aspect"]
        for cues, spans in (({}, []), ({}, [[0, 2, 3]]), ({}, [[1, 1, 3]]), ({}, [[0, 1, 2]]),
                            ({}, original * 2), (None, original), ({"aspect": None}, original),
                            ({"aspect": "previous"}, original)):
            claim["cues"] = cues
            claim["evidence"]["aspect"] = spans
            with self.subTest(cues=cues, spans=spans), self.assertRaises(ContractError):
                project_decoded(turns, raw)

    def test_shared_empty_cues_do_not_link_distinct_aspect_readings(self):
        turns = dialogue("🌿我买了花瓶。", "我明天去北京。")
        raw = decode_dialogue(turns, route="s90-engine-modal")
        shared = {"question": False}
        for event in raw["events"]:
            event["attribution"]["cues"] = shared
        out = project_decoded(turns, raw)
        self.assertEqual([e["upstream"]["attribution"]["cues"] for e in out["events"]],
                         [dict(question=False, aspect="perfective"), dict(question=False, aspect="prospective")])
        self.assertEqual(shared, {"question": False})

    def test_reported_short_denial_links_the_experiencer_without_adding_a_second_speech_actor(self):
        turns = dialogue("🌿娜娜昨晚失眠了。", "又喝咖啡了？", "她说没有。")
        turns[1]["speaker"] = "B"
        raw = decode_dialogue(turns, route="s90-engine-modal")
        out = project_decoded(turns, raw)
        head, answer = out["events"][-2:]
        self.assertEqual(head["predicate"], [2, 1, 2])
        self.assertEqual(head["status"], "asserted")
        self.assertEqual(head["arguments"], [dict(a, status="asserted") for a in raw["events"][-2]["arguments"]])
        self.assertEqual(answer["source_span"], [0, 2, 4])
        self.assertEqual(answer["support"]["sources"][0]["question"], [1, 1, 2])
        self.assertTrue(answer["negated"] and answer["quoted"])
        self.assertEqual(answer["status"], "not_asserted")
        self.assertEqual([e["predicate"] for e in out["events"]], [e["predicate"] for e in raw["events"]])

    def test_stale_owner_is_not_reused_and_conflicting_inputs_fail_before_projection(self):
        turns = dialogue("🍃我买了茶。")
        raw = decode_dialogue(turns, route="external_b")
        raw["events"][0]["source_span"] = [0, 2, 3]
        self.assertNotIn("source_span", project_decoded(turns, raw)["events"][0])
        for problem in ("triple", "predicate", "role", "span"):
            broken = deepcopy(raw)
            event = broken["events"][0]
            if problem == "triple":
                broken["triples"].pop()
            elif problem == "predicate":
                broken["events"].append(deepcopy(event))
            elif problem == "role":
                event["arguments"].append(dict(event["arguments"][0], span=[0, 0, 2]))
                broken["triples"].append(dict(broken["triples"][0], span=[0, 0, 2]))
            else:
                broken["argument_candidates"][0]["span"] = [0, 1, 3]
            with self.subTest(problem=problem), self.assertRaises(ContractError):
                project_decoded(turns, broken)
