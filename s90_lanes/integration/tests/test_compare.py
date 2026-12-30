from copy import deepcopy
import unittest

from s90_integrated import score
from s90_integrated.decoder import decode_dialogue
from s90_lanes.integration import analyze_dialogue
from s90_lanes.integration.scripts import compare
from s90_lanes.integration.tests.test_api import lanes


class ComparisonTests(unittest.TestCase):
    def test_fallback_preserves_the_complete_semantic_payload(self):
        for row in score._load(score.INPUT):
            turns = row["turns"]
            original = deepcopy(turns)
            baseline = decode_dialogue(turns)
            with lanes():
                output = analyze_dialogue(turns)
            self.assertEqual(turns, original)
            self.assertEqual(output["diagnostics"]["selected"], "s90_integrated")
            for field in ("schema", "triples", "entities", "argument_candidates", "candidates"):
                self.assertEqual(output[field], baseline[field])
            for frame in baseline["events"]:
                frame.setdefault("memory_eligible", False)
                frame.setdefault("unresolved", frame["status"] == "unknown")
            self.assertEqual(output["events"], baseline["events"])
            self.assertEqual(output["consumer_views"]["core"]["events"], baseline["events"])
            self.assertFalse(output["consumer_views"]["life"]["events"])

    def test_extra_roles_or_wrong_status_are_not_exact_matches(self):
        reference = {"predicate": [1, 0, 1], "status": "asserted",
                     "arguments": [{"role": "actor", "span": [0, 0, 1]}]}
        gold = {"events": [reference]}
        extra = dict(reference, arguments=[*reference["arguments"], {"role": "time", "span": [0, 1, 2]}])
        for events in ([], [extra], [dict(reference, status="unknown")], [reference, reference]):
            metrics = compare._extra_metrics([gold], [{"events": events, "triples": []}])
            self.assertEqual(metrics["exact_event_hits"], 0)
            self.assertEqual(metrics["historical_gold"], 1)
            self.assertIsNone(metrics["historical_precision"])
        triples = [dict(argument, predicate=reference["predicate"]) for argument in extra["arguments"]]
        metrics = compare._extra_metrics([gold], [dict(gold, triples=triples)])
        self.assertEqual(metrics["historical_precision"], .5)
        self.assertEqual(metrics["exact_event_accuracy"], 1)

    def test_missing_scope_predictions_count_as_misses(self):
        scopes = compare._probe_scopes(lambda turns: {"events": []})
        self.assertEqual(set(scopes), {"assertion", "negation", "quotation", "hypothesis"})
        for counts in scopes.values():
            self.assertEqual(counts, dict(cases=2, matched=0, factuality=0, source=0))
        for _, text, start, end, _, _ in compare._PROBES:
            surface = text.encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")
            self.assertIn(surface, {"买", "喜欢"})

    def test_long_material_contains_required_dialogue_edges(self):
        self.assertEqual(len(compare._LONG_DIALOGUE), 20)
        material = "".join(turn["text"] for turn in compare._LONG_DIALOGUE)
        for marker in ("更正", "取消", "还没有确认", "𠮷", "🧑🏽‍💻"):
            self.assertIn(marker, material)

    def test_repeat_and_nearest_rank(self):
        with self.assertRaises(ValueError):
            compare.compare("s90-engine", 0)
        self.assertEqual(compare._percentiles([2000000, 1000000, 3000000]), dict(p50=2, p95=3, p99=3))
        with lanes():
            report = compare.compare("s90-engine", 1)
        self.assertEqual(report["selected"], ["s90_integrated"] * 3)
        self.assertEqual(report["two_turn"]["samples"], 3)
        self.assertEqual(report["twenty_turn"]["samples"], 1)
        self.assertGreater(report["twenty_turn"]["dialogs_per_second"], 0)
