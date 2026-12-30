"""Paired comparisons on public development data, with no route changes."""
from unittest import TestCase

from s90_integrated.schema import utf16_offsets
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import project
from s90_lanes.predicate import decode_boundary
from s90_lanes.predicate.boundary_predictor import predict
from s90_lanes.predicate.data import gold_spans, load_split


class BoundaryDevTests(TestCase):
    def compare(self, rows):
        from s90_lanes.predicate.boundary_diagnostics import _false_positives

        def evaluate(decode):
            outputs = [project(decode(row["turns"])) for row in rows]
            metrics = score_all(rows, outputs)
            return outputs, metrics, _false_positives(outputs, metrics)

        old, before, old_fp = evaluate(predict)
        new, after, new_fp = evaluate(decode_boundary)
        for row, original, integrated in zip(rows, old, new, strict=True):
            targets = {tuple(e["predicate"]) for e in row["gold"]["events"]}
            for key in ("candidates", "events"):
                baseline = {tuple(c["predicate"]) for c in original[key]}
                current = {tuple(c["predicate"]) for c in integrated[key]}
                self.assertEqual(len(current), len(integrated[key]))
                self.assertTrue(targets & baseline <= current, (row["id"], key))
        self.assertGreaterEqual(after["predicate_candidate_recall"], .90)
        self.assertGreater(after["predicate_hit"], before["predicate_hit"])
        self.assertLessEqual(after["refused"], before["refused"])
        self.assertGreaterEqual(after["negative_accuracy"], before["negative_accuracy"])
        for key in ("candidates", "events"):
            self.assertLess(new_fp[key], old_fp[key])
        return before, after

    def test_eval_dev_preserves_coverage_and_improves_selection(self):
        before, after = self.compare(read_rows("dev"))
        self.assertEqual(after["role_misses"]["no_candidate"], 0)
        self.assertLess(after["role_misses"]["not_selected"], before["role_misses"]["not_selected"])
        self.assertGreater(after["role_f1"], before["role_f1"])

    def test_research_dev_recovers_missing_predicates_and_roles(self):
        from s90_lanes.predicate.boundary_diagnostics import _research_dev

        before, after = self.compare(_research_dev())
        self.assertGreater(after["predicate_candidates_hit"], before["predicate_candidates_hit"])
        self.assertLess(after["role_misses"]["no_candidate"], before["role_misses"]["no_candidate"])
        self.assertGreater(after["role_f1"], before["role_f1"])

    def test_synthetic_dev_recovers_compounds(self):
        rows = []
        for sample in load_split("dev"):
            turns = sample["turns"]
            events = []
            for index, start, end in gold_spans(sample):
                offsets = utf16_offsets(turns[index]["text"])
                events.append(dict(predicate=[index, offsets[start], offsets[end]]))
            rows.append(dict(id=sample["id"], turns=turns, gold=dict(events=events)))
        before, after = self.compare(rows)
        self.assertGreater(after["predicate_candidates_hit"], before["predicate_candidates_hit"])
