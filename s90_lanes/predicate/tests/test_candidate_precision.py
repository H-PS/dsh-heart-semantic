"""Paired checks on public data with the same frozen search and scorer."""
from collections import Counter
from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import utf16_offsets
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import project
from s90_lanes.predicate import boundary, boundary_predictor, decode_boundary
from s90_lanes.predicate.boundary_diagnostics import _research_dev
from s90_lanes.predicate.data import gold_spans, load_split


def _synthetic_dev():
    rows = []
    for sample in load_split("dev"):
        turns = sample["turns"]
        events = []
        for index, start, end in gold_spans(sample):
            offsets = utf16_offsets(turns[index]["text"])
            events.append(dict(predicate=[index, offsets[start], offsets[end]]))
        rows.append(dict(id=sample["id"], turns=turns, gold=dict(events=events)))
    return rows


def _evaluate(rows, *, control=False):
    # Disable only the new local constraints in the control arm. Both arms
    # run the public route on turns alone before any gold alignment.
    with ExitStack() as stack:
        if control:
            for module, name in ((boundary, "_ground_phrases"), (boundary, "_protect_sites"),
                                 (boundary, "_bind_results"), (boundary_predictor, "_expire_bound_objects")):
                stack.enter_context(patch.object(module, name, lambda *args: None))
        outputs = [project(decode_boundary(row["turns"])) for row in rows]

    # A wrong role on a correct predicate is a separate source of error.
    # Count only propagation from a predicate at a non-gold position.
    propagated = Counter()
    hits = set()
    for row, output in zip(rows, outputs, strict=True):
        gold = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        for key in ("candidates", "events", "argument_candidates", "triples"):
            for item in output[key]:
                pred = tuple(item["predicate"])
                if pred not in gold:
                    propagated[key] += 1
                elif key in ("candidates", "events"):
                    hits.add((row["id"], key, pred))
    return score_all(rows, outputs), propagated, hits


class PrecisionDevTests(TestCase):
    def compare(self, rows):
        self.assertTrue(rows)
        before, old_errors, old_hits = _evaluate(rows, control=True)
        after, errors, hits = _evaluate(rows)
        self.assertFalse(old_hits - hits)
        self.assertLessEqual(after["refused"], before["refused"])
        self.assertGreaterEqual(after["negative_accuracy"], before["negative_accuracy"])
        self.assertGreaterEqual(after["historical_role_hit"], before["historical_role_hit"])
        self.assertLessEqual(after["historical_role_predicted"] - after["historical_role_hit"],
                             before["historical_role_predicted"] - before["historical_role_hit"])
        for key in ("candidates", "events", "argument_candidates", "triples"):
            self.assertLessEqual(errors[key], old_errors[key], key)
        return before, after, old_errors, errors

    def test_fewer_roles_on_wrong_predicates_without_losing_correct_frames(self):
        for label, rows in (("train", read_rows("train")), ("dev", read_rows("dev")),
                            ("research", _research_dev())):
            with self.subTest(split=label):
                before, after, old_errors, errors = self.compare(rows)
                for key in ("argument_candidates", "triples"):
                    self.assertLess(errors[key], old_errors[key], key)
                for key in ("predicate_candidate_precision", "predicate_hit", "role_hit", "role_f1",
                            "strict_complete_event_accuracy"):
                    self.assertGreater(after[key], before[key], key)

    def test_synthetic_predicate_only_split_retains_each_hit(self):
        self.compare(_synthetic_dev())
