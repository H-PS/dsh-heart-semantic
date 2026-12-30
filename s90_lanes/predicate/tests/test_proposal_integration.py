"""Verify the real S90 engine handoff and the isolated default baseline."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_integrated import decoder
from s90_integrated.schema import ContractError, validate_result
from s90_lanes.argument import api as argument
from s90_lanes.crossturn import api as tracker
from s90_lanes.integration import analyze_dialogue
from s90_lanes.predicate import api, segments


class ProposalIntegration(TestCase):
    def setUp(self):
        self.turns = [
            dict(speaker="甲", text="🎈我喜欢小花。"),
            dict(speaker="乙", text="𠀀请把门打开。"),
            dict(speaker="甲", text="🧵请取回来。"),
            dict(speaker="乙", text="谁来收拾？"),
            dict(speaker="甲", text="我来。"),
        ]

    def test_engine_keeps_labels_and_all_spans_but_only_seeds_active_rows(self):
        before = deepcopy(self.turns)
        raw = api.predict_candidates(self.turns)
        ranked = api.predict_engine_candidates(self.turns)
        labels = [(r["span"], r["kind"]) for r in raw]
        self.assertEqual([(r["span"], r["kind"]) for r in ranked], labels)
        for expected in (([0, 3, 5], "state"), ([1, 5, 7], "implicit"), ([2, 3, 6], "compound"),
                         ([3, 2, 4], "explicit"), ([4, 1, 2], "ellipsis")):
            self.assertIn(expected, labels)
        active = [r for r in ranked if "fusion:alternative" not in r["evidence"]]
        self.assertTrue(0 < len(active) < len(ranked))
        with patch.object(argument, "predict_arguments", wraps=argument.predict_arguments) as arguments, \
                patch.object(tracker, "resolve", wraps=tracker.resolve) as resolve:
            result = decoder.decode_dialogue(self.turns, route="s90-engine")
        self.assertEqual(self.turns, before)
        validate_result(result, self.turns)
        self.assertEqual(result["diagnostics"]["errors"], {})
        self.assertEqual(result["diagnostics"]["selected"], "candidate")
        self.assertEqual(result["diagnostics"]["stages"]["predicate"], "RUN")
        arguments.assert_called_once_with(self.turns, ranked)
        resolve.assert_called_once()
        seeds = resolve.call_args.args[1]
        self.assertEqual([(s["predicate"], s["kind"], s["confidence"], s["evidence"]) for s in seeds],
                         [(r["span"], r["kind"], r["score"], r["evidence"]) for r in active])
        self.assertTrue(all(s["status"] == "candidate" and not s["memory_eligible"] for s in seeds))
        # Joint inference can boost confidence, but the proposal identity must survive.
        self.assertEqual([(c["predicate"], c["kind"], c["evidence"]) for c in result["candidates"]],
                         [(r["span"], r["kind"], r["evidence"]) for r in ranked])
        self.assertTrue(all(c["status"] == "candidate" for c in result["candidates"]))

    def test_default_and_shadow_preserve_the_external_b_pool(self):
        primary = decoder.decode_dialogue(self.turns, route="external_b")
        self.assertTrue(primary["candidates"])
        with patch.object(api, "predict_engine_candidates", wraps=api.predict_engine_candidates) as rank:
            default = analyze_dialogue(self.turns)
            rank.assert_not_called()
            shadow = analyze_dialogue(self.turns, {"mode": "shadow"})
            rank.assert_called_once_with(self.turns)
        self.assertEqual(default["diagnostics"]["stages"]["predicate"], "NOT_RUN")
        self.assertEqual(shadow["diagnostics"]["shadow"]["status"], "RUN")
        for key in ("candidates", "argument_candidates", "triples"):
            self.assertEqual(default[key], primary[key])
            self.assertEqual(shadow[key], primary[key])

    def test_ranker_cannot_relabel_move_or_drop_a_proposal(self):
        rows = api.predict_candidates(self.turns)
        changed = dict(rows[0], kind="compound" if rows[0]["kind"] != "compound" else "state")
        moved = dict(rows[0], span=[0, 0, 2])
        for invalid in ([changed, *rows[1:]], [moved, *rows[1:]], rows[1:]):
            with self.subTest(first=invalid[0]["span"]), patch.object(segments, "rerank", return_value=invalid):
                with self.assertRaises(ContractError):
                    api.predict_engine_candidates(self.turns)

    def test_in_place_shift_of_shared_span_is_detected(self):
        def shift(turns, pool, reference, model, **options):
            reference[0]["span"][:] = [0, 0, 2]
            return reference

        with patch.object(segments, "rerank", side_effect=shift), self.assertRaises(ContractError):
            api.predict_engine_candidates(self.turns)

    def test_corrupt_label_uses_the_single_baseline_fallback(self):
        def corrupt(turns, pool, reference, model, **options):
            reference[0]["kind"] = "mental"
            return reference

        primary = decoder.decode_dialogue(self.turns)
        with patch.object(segments, "rerank", side_effect=corrupt), \
                patch.object(decoder, "decode_dialogue", wraps=decoder.decode_dialogue) as baseline, \
                patch.object(argument, "predict_arguments", wraps=argument.predict_arguments) as arguments:
            result = analyze_dialogue(self.turns, {"mode": "candidate"})
        self.assertEqual(result["diagnostics"]["errors"], {"predicate": "ContractError"})
        self.assertEqual(result["diagnostics"]["predicate_decoder"], "fallback")
        baseline.assert_called_once_with(self.turns)
        expected = [dict(span=c["predicate"], kind="explicit", score=c["confidence"],
                         evidence=c["evidence"]) for c in primary["candidates"]]
        arguments.assert_called_once_with(self.turns, expected)
        self.assertFalse(any(e["memory_eligible"] for e in result["events"]))
