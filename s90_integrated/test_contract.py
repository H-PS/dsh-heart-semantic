from __future__ import annotations

from copy import deepcopy
import unittest
from unittest.mock import patch

from .decoder import decode_dialogue
from .schema import ContractError, validate_result, validate_span


class S90ContractTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            {"speaker": "A", "text": "🎈小池买了花瓶。"},
            {"speaker": "B", "text": "她后来又摔坏了。"},
        ]

    def test_utf16_span_contract(self):
        self.assertEqual(validate_span([0, 0, 2], self.turns), [0, 0, 2])
        with self.assertRaises(ContractError):
            validate_span([0, 1, 2], self.turns)

    def test_external_b_adapter_preserves_original_span_and_roles(self):
        result = decode_dialogue(self.turns, route="external_b")
        self.assertEqual(result["schema"], "heart.semantic.v1")
        self.assertTrue(result["events"])
        for event in result["events"]:
            self.assertEqual(len(event["predicate"]), 3)
            for argument in event["arguments"]:
                self.assertEqual(len(argument["span"]), 3)
                self.assertIn("provenance", argument)

    def test_integrated_route_keeps_primary_once_and_records_missing_shadows(self):
        primary = decode_dialogue(self.turns, route="external_b")
        integrated = decode_dialogue(
            self.turns,
            route="s90-integrated",
            shadow_routes=["local_s89", "s88"],
        )
        primary_keys = {
            (tuple(event["predicate"]), argument["role"], tuple(argument["span"]))
            for event in primary["events"] for argument in event["arguments"]
        }
        integrated_keys = {
            (tuple(event["predicate"]), argument["role"], tuple(argument["span"]))
            for event in integrated["events"] for argument in event["arguments"]
        }
        self.assertEqual(integrated_keys, primary_keys)
        shadows = integrated["diagnostics"]["integration"]["shadows"]
        self.assertEqual([item["status"] for item in shadows], ["NOT_RUN", "NOT_RUN"])

    def test_engine_uses_real_stages_and_canonical_arguments(self):
        before = deepcopy(self.turns)
        result = decode_dialogue(self.turns, route="s90-engine")
        validate_result(result, before)
        self.assertEqual(self.turns, before)
        self.assertEqual(result["diagnostics"]["stages"], dict.fromkeys(
            ["predicate", "argument", "crossturn", "joint"], "RUN"))
        self.assertEqual(result["diagnostics"]["selected"], "candidate")
        self.assertEqual(result["provenance"]["route"], "s90-engine")
        self.assertEqual(set(result["consumer_views"]), {"core", "emotion", "attention", "life"})
        self.assertTrue(result["events"])
        for event in result["events"]:
            self.assertNotIn("roles", event)
            self.assertIn("upstream_provenance", event)
            for item in [event, *event["arguments"]]:
                self.assertEqual(item["provenance"], result["provenance"])

    def test_engine_shadow_does_not_replace_baseline(self):
        primary = decode_dialogue(self.turns)
        shadowed = decode_dialogue(self.turns, shadow_routes=["s90-engine"])
        self.assertEqual(primary["events"], shadowed["events"])
        self.assertEqual(shadowed["diagnostics"]["integration"]["shadows"][0]["status"], "RUN")

    def test_engine_fallback_remains_observable(self):
        with patch("s90_lanes.joint.api.decode", side_effect=ValueError()):
            result = decode_dialogue(self.turns, route="s90-engine")
        self.assertEqual(result["diagnostics"]["selected"], "s90_integrated")
        self.assertEqual(result["diagnostics"]["stages"]["joint"], "NOT_RUN")
        self.assertEqual(result["events"][0]["upstream_provenance"]["route"], "external_b")


if __name__ == "__main__":
    unittest.main()
