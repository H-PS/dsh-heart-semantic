"""Round trips between the stage inputs and heart.semantic.v1 collections."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import ContractError
from s90_lanes.argument.api import predict_arguments
from s90_lanes.crossturn.api import resolve
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import check_projection, project
from s90_lanes.integration.api import _result, _seed_events, analyze_dialogue
from s90_lanes.joint import bind_roles, decode
from s90_lanes.predicate.api import predict_engine_candidates


class JointFieldTests(unittest.TestCase):
    def setUp(self):
        self.turns = [dict(speaker="A", text="🎈小林昨天买了书。")]
        self.seed = dict(span=[0, 6, 7], score=.95, kind="explicit", evidence=["upstream"])
        self.arguments = predict_arguments(self.turns, [self.seed])
        self.context = resolve(self.turns, _seed_events([self.seed], self.arguments))

    def ranked(self, seeds, arguments):
        return decode(self.turns, seeds, arguments, self.context, rank_links=True)

    def test_default_candidates_before_and_after_an_explicit_stage_conversion(self):
        default = decode_dialogue(self.turns)
        candidates = default["candidates"]
        arguments = default["argument_candidates"]
        self.assertTrue(candidates and arguments)
        stages = [dict(span=c["predicate"], score=c["confidence"], kind=c.get("kind", "explicit"),
                       evidence=c["evidence"]) for c in candidates]
        links = [dict(a, evidence=a.get("evidence", [])) for a in arguments]
        original = deepcopy(default)
        expected = self.ranked(stages, links)
        actual = self.ranked(candidates, arguments)
        self.assertEqual(original, default)
        self.assertEqual(actual, expected)
        self.assertTrue(actual["argument_candidates"])
        self.assertEqual({tuple(c["predicate"]) for c in actual["candidates"]},
                         {tuple(c["predicate"]) for c in candidates})
        self.assertEqual([c["confidence"] for c in actual["candidates"]],
                         [c["confidence"] for c in sorted(candidates, key=lambda c: c["predicate"])])

    def test_missing_kind_matches_stage_default_even_for_state_predicates(self):
        turns = [dict(speaker="A", text="我喜欢茶。")]
        pool = [dict(predicate=[0, 1, 3], confidence=.9)]
        result = decode(turns, pool, [], resolve(turns, []), rank_links=True)
        self.assertEqual(result["candidates"][0]["kind"], "explicit")
        self.assertEqual(result["events"][0]["kind"], "explicit")

    def test_tuple_time_and_score_alias_survive_the_actual_link_model(self):
        expected = self.ranked([self.seed], self.arguments)
        candidate = dict(predicate=(0, 6, 7), confidence=.95, evidence=["upstream"])
        links = [dict(predicate=tuple(a["predicate"]), role=a["role"], span=tuple(a["span"]),
                      score=a["confidence"], evidence=a["evidence"]) for a in self.arguments]
        original = deepcopy((candidate, links))
        result = self.ranked([candidate], links)
        self.assertEqual((candidate, links), original)
        self.assertEqual(expected, result)
        event, = result["events"]
        for items in (result["argument_candidates"], result["triples"], event["arguments"]):
            self.assertIn([0, 4, 6], [a["span"] for a in items if a["role"] == "time"])
        self.assertIn("昨天", [e["text"] for e in result["entities"] if e["kind"] == "time"])
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(_result(deepcopy(result), self.turns), result)
        check_projection(project(result))

    def test_link_features_accept_missing_evidence_on_selected_triples(self):
        supplied = [dict(predicate=[0, 6, 7], role="time", span=[0, 4, 6], confidence=.95)]
        self.assertEqual(self.ranked([self.seed], supplied),
                         self.ranked([self.seed], [dict(supplied[0], evidence=[])]))

    def test_invalid_coordinates_cannot_be_ranked_as_the_original_mention(self):
        for invalid in ([False, 4, 6], [0, 1, 3], [0, 4, 6.0], [1, 4, 6]):
            with self.subTest(span=invalid):
                bad = dict(predicate=[0, 6, 7], role="time", span=invalid, confidence=.95, evidence=[])
                self.assertEqual(self.ranked([self.seed], [bad]), self.ranked([self.seed], []))
        for extra in (dict(predicate=[0, 4, 6]), dict(confidence=.1)):
            with self.subTest(extra=extra), self.assertRaises(ContractError):
                self.ranked([dict(self.seed, **extra)], self.arguments)

    def test_empty_ranked_pool_does_not_invent_unvoted_lexical_predictions(self):
        with patch("s90_lanes.predicate.api.predict_engine_candidates", return_value=[]):
            result = analyze_dialogue(self.turns, dict(mode="candidate"))
        self.assertEqual(result["diagnostics"]["errors"], {})
        self.assertEqual(result["diagnostics"]["stages"]["joint"], "RUN")
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["events"], [])

    def test_standalone_lexical_output_is_reusable_by_the_binder(self):
        local = decode(self.turns, [], [])
        self.assertTrue(local["candidates"])
        bound = bind_roles(self.turns, local["candidates"])
        self.assertEqual([c["predicate"] for c in bound["candidates"]],
                         [c["predicate"] for c in local["candidates"]])
        check_projection(project(bound))

    def test_dev_semantic_inputs_match_all_five_engine_collections(self):
        rows = read_rows("dev")
        self.assertTrue(rows)
        for index, row in enumerate(rows):
            with self.subTest(index=index):
                turns = row["turns"]
                stages = predict_engine_candidates(turns)
                links = predict_arguments(turns, stages)
                context = resolve(turns, _seed_events(stages, links))
                semantic = [dict(predicate=tuple(c["span"]), confidence=c["score"], status="candidate",
                                 kind=c["kind"], evidence=c["evidence"]) for c in stages]
                actual = decode(turns, semantic, links, context, rank_links=True)
                check_projection(project(actual))
                engine = analyze_dialogue(turns, dict(mode="candidate"))
                self.assertEqual(engine["diagnostics"]["errors"], {})
                for field in ("candidates", "argument_candidates", "events", "entities", "triples"):
                    self.assertEqual(actual[field], engine[field], field)
