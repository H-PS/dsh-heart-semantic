"""Paired public dev regression. Both decoders receive only the raw dialogue."""
from collections import Counter
from unittest import TestCase

from s90_lanes.eval.api import _events, score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import measure, project, check_projection
from s90_lanes.integration.api import _pipeline


def _summary(rows, label, outputs):
    scores = score_all(rows, outputs)
    keys = ("samples", "turns", "role_hit", "role_predicted", "role_gold", "role_precision", "role_recall",
            "role_f1", "predicate_hit", "predicate_predicted", "predicate_candidates_hit", "candidate_pool_per_turn",
            "argument_oracle_hit", "historical_role_hit", "historical_role_predicted", "strict_complete_event_accuracy",
            "refused", "role_misses", "attribute_misses")
    print(label, {k: scores[k] for k in keys})
    print("domain F1", {k: v["role_f1"] for k, v in scores["by_domain"].items()})
    return scores


class EngineDev(TestCase):
    def test_engine(self):
        rows = read_rows("dev")
        dialogues = [row["turns"] for row in rows]
        run = measure(dialogues, route="s90-engine")
        self.assertEqual(run["performance"]["predictor_calls"], len(rows))
        self.assertTrue(rows)
        controls, boundaries = [], []
        for turns, output in zip(dialogues, run["outputs"], strict=True):
            raw = _pipeline(turns, selected_label="candidate", refine_frames=False)
            self.assertFalse(raw["diagnostics"]["errors"])
            base = project(raw)
            check_projection(base)
            self.assertEqual(base["candidates"], output["candidates"])
            controls.append(base)
            partial = _pipeline(turns, selected_label="candidate", bind_slots=False)
            self.assertFalse(partial["diagnostics"]["errors"])
            check_projection(partial)
            boundaries.append(project(partial))
        before = _summary(rows, "ranked", controls)
        intermediate = _summary(rows, "boundaries", boundaries)
        after = _summary(rows, "s90-engine", run["outputs"])
        print("engine CPU ms", {k: run["performance"][k] for k in ("cpu_ms_p50", "cpu_ms_p95")})
        self.assertGreater(intermediate["role_f1"], before["role_f1"])
        self.assertGreater(after["role_f1"], intermediate["role_f1"])
        for field in ("predicate_hit", "role_precision", "role_recall", "role_f1", "argument_oracle_hit",
                      "historical_role_hit", "historical_role_precision", "strict_complete_event_accuracy"):
            self.assertGreater(after[field], before[field], field)
        for domain, scores in before["by_domain"].items():
            self.assertGreaterEqual(after["by_domain"][domain]["role_f1"], scores["role_f1"], domain)
        self.assertLessEqual(after["refused"], before["refused"])

    def test_public_controls(self):
        from s90_lanes.integration.history_eval import panel

        for name in ("crossturn", "transfer", "devset", "train"):
            with self.subTest(name=name):
                rows = panel(name)
                self.assertTrue(rows)
                dialogues = [r["turns"] for r in rows]
                run = measure(dialogues, route="s90-engine")
                self.assertEqual(run["performance"]["predictor_calls"], len(rows))
                base = []
                for turns in dialogues:
                    raw = _pipeline(turns, selected_label="candidate", refine_frames=False)
                    self.assertFalse(raw["diagnostics"]["errors"])
                    check_projection(raw)
                    base.append(project(raw))
                before, after = (score_all(rows, side) for side in (base, run["outputs"]))
                print(name, len(rows), {k: (before[k], after[k]) for k in
                      ("role_f1", "role_hit", "role_predicted", "historical_role_hit", "refused")})
                self.assertGreaterEqual(after["role_f1"], before["role_f1"])
                self.assertLessEqual(after["refused"], before["refused"])

                lost = Counter()
                for row, a, b in zip(rows, base, run["outputs"], strict=True):
                    turns = row["turns"]
                    _, gold = _events(row["gold"]["events"], turns)
                    _, old = _events(a["events"], turns)
                    _, new = _events(b["events"], turns)
                    for predicate, role, span in (gold & old) - new:
                        lost[role, predicate[0] - span[0]] += 1
                print(name, "lost hits by role and turn distance", sorted(lost.items()))
