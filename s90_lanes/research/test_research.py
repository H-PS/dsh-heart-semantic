from __future__ import annotations

import unittest
from copy import deepcopy

from s90_integrated.schema import ContractError, validate_result, validate_span

from .api import DModel, EModel, decode_d, decode_e
from .core import find_text_span, load_records, materialize_gold, span_to_text, u16_offsets
from .spans import select_intervals


class ResearchRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records()
        cls.turns = cls.records[0]["turns"]
        cls.d = decode_d(cls.turns)
        cls.e = decode_e(cls.turns)

    def test_development_set_has_at_least_forty_dialogues(self):
        self.assertGreaterEqual(len(self.records), 40)
        self.assertEqual(len(self.records), 48)

    def test_all_annotations_resolve_to_original_text(self):
        self.assertTrue(all(len(materialize_gold(row)) == len(row["events"]) for row in self.records))
        self.assertGreaterEqual(sum(len(materialize_gold(row)) for row in self.records), 90)
        for row in self.records:
            for event, gold in zip(row["events"], materialize_gold(row), strict=True):
                for argument, resolved in zip(event["arguments"], gold["arguments"], strict=True):
                    self.assertLessEqual(resolved["span"][0], gold["predicate"][0])
                    self.assertEqual(span_to_text(row["turns"], resolved["span"]), argument["text"])

    def test_invalid_annotations_fail_instead_of_changing_denominator(self):
        for change in ({"text": "不存在"}, {"turn": 1, "text": "她"}, {"occurrence": -1}, {"role": "other"}):
            row = deepcopy(self.records[0])
            row["events"][0]["arguments"][0].update(change)
            with self.assertRaises(ValueError):
                materialize_gold(row)

    def test_utf16_offsets_preserve_astral_character(self):
        self.assertEqual(u16_offsets("🎈小池"), [0, 2, 3, 4])
        self.assertEqual(validate_span([0, 2, 4], self.turns), [0, 2, 4])
        with self.assertRaises(ContractError):
            validate_span([0, 1, 2], self.turns)

    def test_both_routes_return_frozen_schema(self):
        self.assertEqual(self.d["schema"], "heart.semantic.v1")
        self.assertEqual(self.e["schema"], "heart.semantic.v1")
        for result in (self.d, self.e):
            self.assertIn("events", result)
            self.assertIn("candidates", result)
            self.assertIn("argument_candidates", result)
            self.assertIn("entities", result)
            self.assertIn("triples", result)
            self.assertIn("diagnostics", result)

    def test_predicate_candidates_have_candidate_status(self):
        self.assertGreaterEqual(len(self.d["candidates"]), 2)
        self.assertGreaterEqual(len(self.e["candidates"]), 2)
        for result in (self.d, self.e):
            self.assertTrue(all(item["status"] == "candidate" for item in result["candidates"]))
            self.assertTrue(all(0.0 <= item["confidence"] <= 1.0 for item in result["candidates"]))

    def test_event_predicates_and_arguments_stay_inside_input(self):
        for result in (self.d, self.e):
            for event in result["events"]:
                self.assertIn(event["status"], {"asserted", "possible", "not_asserted", "unknown"})
                self.assertIn(span_to_text(self.turns, event["predicate"]), {"买", "摔坏"})
                for argument in event["arguments"]:
                    self.assertIn(argument["role"], {"actor", "theme", "experiencer", "time", "location", "instrument", "cause", "result", "recipient"})
                    self.assertGreater(argument["span"][2], argument["span"][1])
                    self.assertIn("provenance", argument)

    def test_cross_turn_theme_and_actor_are_recovered_in_full_fit(self):
        for result in (self.d, self.e):
            meanings = {(event["lemma"], argument["role"], tuple(argument["span"])) for event in result["events"] for argument in event["arguments"]}
            self.assertIn(("摔坏", "actor", (0, 2, 4)), meanings)
            self.assertIn(("摔坏", "theme", (0, 6, 8)), meanings)

    def test_negation_and_hypothesis_statuses(self):
        negation = decode_d(self.records[2]["turns"])
        hypothesis = decode_e(self.records[3]["turns"])
        self.assertTrue(any(event["status"] == "not_asserted" for event in negation["events"]))
        self.assertTrue(any(event["status"] == "possible" for event in hypothesis["events"]))
        self.assertTrue(any(event["factuality"] == "not_asserted" for event in negation["events"]))

    def test_routes_have_substantively_distinct_diagnostics(self):
        self.assertEqual(self.d["diagnostics"]["route"], "D")
        self.assertEqual(self.e["diagnostics"]["route"], "E")
        self.assertIn("gram", self.d["diagnostics"]["feature_family"])
        self.assertIn("token", self.e["diagnostics"]["feature_family"])

    def test_explicit_fit_is_reproducible_and_uses_train_count(self):
        train = [row for index, row in enumerate(self.records) if index % 4]
        d_model = DModel().fit(train)
        e_model = EModel().fit(train)
        self.assertEqual(d_model.fitted_records, 36)
        self.assertEqual(e_model.fitted_records, 36)
        self.assertEqual(d_model.decode(self.turns)["schema"], "heart.semantic.v1")
        self.assertEqual(e_model.decode(self.turns)["schema"], "heart.semantic.v1")

    def test_unseen_dialogue_does_not_require_dataset_id(self):
        turns = [{"speaker": "A", "text": "小林把文件放到桌面。"}, {"speaker": "B", "text": "他随后找到了文件。"}]
        for decoder in (decode_d, decode_e):
            result = decoder(turns)
            self.assertEqual(result["schema"], "heart.semantic.v1")
            self.assertTrue(result["candidates"])
            self.assertTrue(all(len(event["predicate"]) == 3 for event in result["events"]))

    def test_provenance_is_present_on_events_candidates_and_triples(self):
        for result in (self.d, self.e):
            self.assertTrue(all(event["provenance"]["route"] in {"research-d", "research-e"} for event in result["events"]))
            self.assertTrue(all(item["provenance"]["artifact"] for item in result["candidates"]))
            self.assertTrue(all(item["provenance"]["route"] for item in result["triples"]))

    def test_no_duplicate_role_triples_within_a_route(self):
        for result in (self.d, self.e):
            keys = {(tuple(item["predicate"]), item["role"], tuple(item["span"])) for item in result["triples"]}
            self.assertEqual(len(keys), len(result["triples"]))

    def test_interval_decoding_is_global_and_allows_touching(self):
        candidates = [{"predicate": [0, 0, 4], "confidence": 0.91},
                      {"predicate": [0, 0, 2], "confidence": 0.80},
                      {"predicate": [0, 2, 4], "confidence": 0.80},
                      {"predicate": [1, 1, 3], "confidence": 0.81}]
        self.assertEqual(select_intervals(candidates, 0.5), candidates[1:])
        self.assertEqual(select_intervals(candidates[::-1], 0.5), candidates[1:])
        self.assertFalse(select_intervals(candidates, 0.95))

    def test_supplementary_han_zwj_and_repeated_occurrences(self):
        turns = [{"speaker": "A", "text": "👩‍🌾𠮷野买了花瓶，后来又买了纸。"}]
        self.assertEqual(find_text_span(turns, 0, "𠮷野"), [0, 5, 8])
        self.assertEqual(find_text_span(turns, 0, "买", 1), [0, 16, 17])
        for decode in (decode_d, decode_e):
            result = decode(turns)
            validate_result(result, turns)
            buys = [event for event in result["events"] if event["lemma"] == "买"]
            self.assertEqual([event["predicate"] for event in buys], [[0, 8, 9], [0, 16, 17]])
            self.assertIn([0, 5, 8], [item["span"] for item in buys[0]["arguments"]])
            for item in result["entities"] + result["argument_candidates"]:
                self.assertTrue(validate_span(item["span"], turns))

    def test_invalid_inputs_and_no_event(self):
        for decode in (decode_d, decode_e):
            for bad in ([], [{}], [{"speaker": "A", "text": "  "}], [{"speaker": "A", "text": "\ud800"}]):
                with self.assertRaises(ContractError):
                    decode(bad)
            result = decode([{"speaker": "A", "text": "嗯。🙂"}])
            self.assertEqual(result["events"], [])
            self.assertEqual(result["triples"], [])

    def test_scope_and_memory_barrier(self):
        turns = [{"speaker": "A", "text": "小池说“我没有买花瓶”，小赵买了书。"}]
        for decode in (decode_d, decode_e):
            buys = [event for event in decode(turns)["events"] if event["lemma"] == "买"]
            self.assertEqual([event["status"] for event in buys], ["not_asserted", "asserted"])
            self.assertEqual([event["source"] for event in buys], ["quotation", "speaker"])
            self.assertFalse(buys[0]["memory_eligible"])
            self.assertTrue(buys[1]["memory_eligible"])
            denied = [{"speaker": "A", "text": "小池没买花瓶。"}, self.turns[1]]
            last = [event for event in decode(denied)["events"] if event["lemma"] == "摔坏"][0]
            self.assertTrue(last["unresolved"])
            self.assertFalse(last["memory_eligible"])
            self.assertTrue(all(item["span"][0] == 1 for item in last["arguments"]))

    def test_reporting_clause_can_contain_another_predicate(self):
        turns = [{"speaker": "A", "text": "小池说“我买了花瓶”。"}]
        for decode in (decode_d, decode_e):
            result = decode(turns)
            reporting = find_text_span(turns, 0, "说")
            clauses = [span_to_text(turns, item["span"]) for item in result["argument_candidates"]
                       if item["predicate"] == reporting and item["role"] == "theme"]
            self.assertIn("我买了花瓶", clauses)
            self.assertTrue(any(event["lemma"] == "买" and not event["memory_eligible"] for event in result["events"]))

    def test_fifty_turn_expiry_prefix_stability_and_no_mutation(self):
        turns = [self.turns[0]] + [{"speaker": "A", "text": "嗯。"}] * 48 + [self.turns[1]]
        before = deepcopy(turns)
        for decode in (decode_d, decode_e):
            result = decode(turns)
            self.assertEqual(turns, before)
            self.assertEqual(decode(turns), result)
            self.assertEqual(decode(turns[:1])["events"], [event for event in result["events"] if event["predicate"][0] == 0])
            self.assertTrue(result["events"][-1]["unresolved"])
            for item in result["argument_candidates"]:
                self.assertIn(item["predicate"][0] - item["span"][0], range(5))

    def test_fitted_models_do_not_cache_other_folds(self):
        for model in (DModel(), EModel()):
            model.fit(self.records)
            model.fit(self.records[1:])
            self.assertNotIn("摔坏", model.predicate_lexicon)
            self.assertNotIn("小池", model.mention_lexicon)
            self.assertNotIn("小池", getattr(model, "role_priors", {}))
            self.assertEqual(model.fitted_records, 47)


if __name__ == "__main__":
    unittest.main()
