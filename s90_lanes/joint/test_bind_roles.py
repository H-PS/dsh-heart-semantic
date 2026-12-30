"""Integration contract for single-pass B-aligned role binding."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError, validate_result
from s90_lanes.argument.api import predict_arguments
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration.api import _result
from s90_lanes.joint import api, bind_roles
from s90_lanes.joint.evidence import decode_aligned
from s90_lanes.predicate import fusion
from s90_lanes.predicate.api import predict_engine_candidates


def dialogue(*texts):
    return [dict(speaker="AB"[i % 2], text=text) for i, text in enumerate(texts)]


class BindRolesTests(unittest.TestCase):
    def test_public_entry_keeps_the_reporter_and_the_spoken_reference(self):
        self.assertIs(bind_roles, api.bind_roles)
        self.assertIn("bind_roles", api.__all__)
        turns = dialogue("🎈小柳昨晚感冒了。", "又喝冰水了？", "她说没有。")
        original = deepcopy(turns)
        with patch.object(fusion, "fuse", wraps=fusion.fuse) as propose:
            result = bind_roles(turns)
        self.assertEqual(propose.call_count, len(turns))
        self.assertEqual(turns, original)
        self.assertEqual(result, decode_aligned(turns))
        self.assertEqual(result["diagnostics"]["route"], "joint-evidence-aligned")
        self.assertNotIn("predicate_source", result["diagnostics"])
        denial = result["events"][-1]
        self.assertEqual(denial["source_span"], [0, 2, 4])
        self.assertEqual(denial["attribution"]["evidence"]["reporter_mention"], [[2, 0, 1]])
        self.assertFalse(denial["memory_eligible"])
        self.assertEqual({a["role"]: a["span"] for a in denial["arguments"]},
                         {"actor": [0, 2, 4], "theme": [1, 2, 4]})

    def test_supplied_pool_is_exhaustive_and_owned_by_the_caller(self):
        turns = dialogue("🎈小刘买了苹果，小赵买了香蕉。")
        pool = [dict(span=[0, 4, 5], score=1, evidence=["upstream"], kind="explicit")]
        original = deepcopy(pool)
        with patch.object(fusion, "fuse", side_effect=AssertionError("second extraction")):
            result = bind_roles(turns, pool)
        event, = result["events"]
        self.assertEqual(event["predicate"], [0, 4, 5])
        self.assertEqual({a["role"]: a["span"] for a in event["arguments"]},
                         {"actor": [0, 2, 4], "theme": [0, 6, 8]})
        candidate, = result["candidates"]
        self.assertEqual(candidate["evidence"], ["upstream"])
        self.assertEqual(candidate["confidence"], 1)
        self.assertEqual(result["diagnostics"]["predicate_source"], "supplied")
        candidate["evidence"].append("consumer")
        candidate["predicate"][1] = 0
        result["argument_candidates"][0]["predicate"][2] = 0
        self.assertEqual(pool, original)

    def test_integration_predicate_stage_can_feed_the_binder_directly(self):
        turns = dialogue("🎈小王来开会。", "你去了吗？", "我参加过。")
        pool = predict_engine_candidates(turns)
        self.assertTrue(pool)
        original = deepcopy(pool)
        result = bind_roles(turns, candidates=pool)
        self.assertEqual(pool, original)
        self.assertTrue(result["events"])
        self.assertEqual(_result(deepcopy(result), turns), result)
        self.assertEqual([(c["predicate"], c["confidence"], c["kind"], c["evidence"])
                          for c in result["candidates"]],
                         sorted((c["span"], c["score"], c["kind"], c["evidence"]) for c in pool))

    def test_empty_and_missing_pools_are_distinct(self):
        turns = dialogue("小林买了书。")
        self.assertTrue(bind_roles(turns)["events"])
        empty = bind_roles(turns, [])
        self.assertEqual(_result(deepcopy(empty), turns), empty)
        for key in ("events", "triples", "entities", "candidates", "argument_candidates"):
            self.assertEqual(empty[key], [])
        minimal = bind_roles(turns, [dict(span=[0, 2, 3], score=0)])
        item, = minimal["candidates"]
        self.assertEqual((item["confidence"], item["kind"], item["evidence"]), (0, "explicit", []))

    def test_default_and_engine_candidates_need_no_handwritten_adapter(self):
        turns = dialogue("🎈小林昨天买了书。", "我今天也买了。")
        for route in ("s90-integrated", "s90-engine"):
            with self.subTest(route=route):
                pool = decode_dialogue(turns, route=route)["candidates"]
                self.assertTrue(pool)
                before = deepcopy(pool)
                seeds = [dict(span=c["predicate"], score=c["confidence"],
                              kind=c.get("kind", "explicit"), evidence=c["evidence"]) for c in pool]
                expected = bind_roles(turns, seeds)
                with patch.object(fusion, "fuse", side_effect=AssertionError("re-extraction")):
                    actual = bind_roles(turns, pool)
                self.assertEqual(pool, before)
                self.assertEqual(actual, expected)
                self.assertEqual(_result(deepcopy(actual), turns), actual)
                check_projection(project(actual))
                self.assertEqual(predict_arguments(turns, pool), predict_arguments(turns, seeds))

    def test_tuple_predicate_and_time_use_list_coordinates_throughout(self):
        turns = dialogue("🎈小林昨天买了书。")
        seed = dict(predicate=(0, 6, 7), confidence=.95, evidence=["upstream"])
        pool = [dict(seed, span=[0, 6, 7], score=.95)]
        result = decode_aligned(turns, candidates=[seed])
        self.assertEqual(result, bind_roles(turns, pool))
        pred89 = dict(predicate=seed["predicate"], prob=.95, evidence=seed["evidence"])
        self.assertEqual(result, bind_roles(turns, [pred89]))
        event, = result["events"]
        self.assertEqual(event["predicate"], [0, 6, 7])
        for name in ("arguments", "triples", "argument_candidates", "entities"):
            items = event[name] if name == "arguments" else result[name]
            key = "kind" if name == "entities" else "role"
            self.assertIn([0, 4, 6], [a["span"] for a in items if a[key] == "time"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)

    def test_mixed_aliases_cannot_retarget_or_rescore_a_predicate(self):
        turns = dialogue("🎈小林昨天买了书。")
        seed = dict(span=[0, 6, 7], score=1)
        for other in ([0, 4, 6], [False, 6, 7], [0, 1, 7], None):
            with self.subTest(other=other):
                for function in (bind_roles, predict_arguments):
                    with self.assertRaises(ContractError):
                        function(turns, [dict(seed, predicate=other)])
        for value in (True, None, .9, "1", float("nan")):
            with self.subTest(value=value), self.assertRaises(ContractError):
                bind_roles(turns, [dict(seed, confidence=value)])
        with self.assertRaises(ContractError):
            bind_roles(turns, [seed, dict(predicate=tuple(seed["span"]), confidence=1)])
        with self.assertRaises(ContractError):
            bind_roles(turns, [dict(seed, prob=0)])

    def test_invalid_dialogues_and_proposals_fail_before_binding(self):
        for turns in ([], None, [{}], dialogue(" "), dialogue("\ud800")):
            with self.assertRaises(ContractError):
                bind_roles(turns, [])
        turns = dialogue("🎈小林买了书。")
        valid = dict(span=[0, 4, 5], score=.8)
        invalid = [dict(valid, span=span) for span in (
            [0, 1, 3], [0, False, 2], [0, 2, 2], [0, 5, 4], [1, 0, 2], [0, 4, 90])]
        invalid.extend(dict(valid, score=score)
                       for score in (True, None, "1", -1, 1.1, float("inf"), float("nan")))
        invalid.extend([{}, None, {"span": valid["span"]}, dict(valid, kind=" "),
                        dict(valid, kind="\ud800"), dict(valid, evidence=["\udc00"]),
                        dict(valid, evidence="x"), dict(valid, evidence=[1])])
        with patch.object(fusion, "fuse", side_effect=AssertionError("unexpected fallback")):
            for pool in ({}, [valid, valid], *([bad] for bad in invalid)):
                with self.subTest(pool=pool), self.assertRaises(ContractError):
                    bind_roles(turns, pool)

    def test_dev_reusing_unsorted_proposals_preserves_the_full_integration_result(self):
        rows = read_rows("dev")
        self.assertTrue(rows)
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                turns = row["turns"]
                original = bind_roles(turns)
                wire = json.loads(json.dumps(original, ensure_ascii=False, allow_nan=False))
                self.assertEqual(_result(wire, turns), original)
                check_projection(project(original))
                pool = [dict(span=c["predicate"], score=c["confidence"],
                             kind=c["kind"], evidence=c["evidence"])
                        for c in reversed(original["candidates"])]
                reused = bind_roles(turns, pool)
                self.assertEqual(reused, bind_roles(turns, list(reversed(wire["candidates"]))))
                validate_result(reused, turns)
                self.assertEqual(reused["diagnostics"].pop("predicate_source"), "supplied")
                self.assertEqual(reused, original)
