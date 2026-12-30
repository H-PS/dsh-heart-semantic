"""Regressions for the paired audit. Optional replay reads only pinned semantic dependencies."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import audit_selection16 as audit, test_eval_selection12 as fixture
else:
    import audit_selection16 as audit, test_eval_selection12 as fixture


P, Q, LOCAL, OLD = fixture.P, fixture.Q, fixture.LOCAL, fixture.OLD


def output(*events, proposals=(), pool=(), active=(), tagged=()):
    result = fixture.output(*[dict(e, memory_eligible=True) for e in events],
                            proposals=proposals, pool=pool)
    for candidate in result["candidates"]:
        p = candidate["predicate"]
        candidate["evidence"] = (["rank:segment"] if p in active else
                                 ["rank:segment", "fusion:alternative"] if p in tagged else [])
    return result


class PairedBuckets(unittest.TestCase):
    def test_history_categories_and_substitutions(self):
        row = dict(fixture.sample(fixture.event(P, LOCAL)), family=1)
        old = output(fixture.event(P, OLD), proposals=[P], pool=[(P, OLD)])
        new = output(fixture.event(Q, OLD), proposals=[Q, OLD], active=[OLD], tagged=[Q])
        result = audit.paired([row], [old], [new])
        totals = result["paired"]
        self.assertEqual(totals["wrong"], dict(base=1, candidate=1, added=1, removed=1, delta=0))
        self.assertEqual(totals["wrong_predicate"]["added"], 1)
        self.assertEqual(totals["wrong_span"]["removed"], 1)
        self.assertEqual(totals["wrong_eligible"]["candidate"], 1)
        self.assertEqual(totals["eligible_not_strict"]["candidate"], 1)
        self.assertEqual(result["activation"]["earlier_only"]["wrong_added"], 1)
        self.assertEqual(result["activation"]["earlier_only"]["wrong_removed"], 1)
        self.assertEqual(result["family_directions"]["wrong"], {"same": 1})
        self.assertEqual(totals["tagged_turns"]["candidate"], 1)
        self.assertEqual(totals["active_turns"]["candidate"], 0)
        self.assertEqual(result["attribution"]["new_wrong_on_new_predicate"], 1)
        self.assertEqual(result["attribution"]["new_active"], 0)
        for arm, prediction in (("base", old), ("candidate", new)):
            audit.reconcile(fixture.metrics(row, prediction), totals, arm)
        totals["wrong"]["added"] += 1
        with self.assertRaises(ValueError):
            audit.reconcile(fixture.metrics(row, new), totals, "candidate")

    def test_misses_and_reachability(self):
        row = fixture.sample(fixture.event(P, OLD))
        for result, expected in (
                (output(), "no_proposal"),
                (output(proposals=[P]), "rejected"),
                (output(fixture.event(), proposals=[P]), "no_link"),
                (output(fixture.event(), proposals=[P], pool=[(P, OLD)]), "wrong_selection"),
                (output(fixture.event(P, OLD), proposals=[P], pool=[(P, OLD)]), "hit")):
            counts = audit.buckets(row, result)
            for key in ("no_proposal", "rejected", "no_link", "wrong_selection", "hit"):
                self.assertEqual(len(counts["history_" + key]), int(key == expected))
            self.assertEqual(len(counts["history_reachable"]), int(expected in ("wrong_selection", "hit")))

    def test_out_of_scope_and_empty_target(self):
        row = dict(fixture.sample(), family=1)
        old = output(fixture.event(OLD), proposals=[OLD])
        new = output(fixture.event(P, OLD), proposals=[OLD, P], active=[P, OLD])
        result = audit.paired([row], [old], [new])
        self.assertEqual(result["activation"]["last"]["turns"], 1)
        self.assertEqual(result["paired"]["false_alarm"]["added"], 1)
        self.assertEqual(result["paired"]["false_history"]["added"], 1)
        self.assertEqual(result["paired"]["turn_exact"]["removed"], 1)
        self.assertEqual(result["attribution"]["new_on_silent"], 1)
        self.assertEqual(result["attribution"]["new_active"], 1)
        with self.assertRaises(ValueError):
            audit.paired([row], [old], [])

    def test_delta_undefined_and_negative(self):
        self.assertEqual(audit.difference({"a": None, "b": 0.5}, {"a": 0, "b": 0.2, "c": 1}),
                         {"a": None, "b": -0.3, "c": None})


class Evidence(unittest.TestCase):
    def test_route_flags(self):
        diag = dict(route="s90-engine", selected="candidate", route_mode="candidate", mode="primary",
                    errors=[], missing_modules=[], input_mutations=[], predicate_decoder="rank:competition",
                    role_decoder="rank:role-v3", segment_decoder="rank:segment-empty",
                    stages=dict.fromkeys(["predicate", "argument", "crossturn", "joint"], "RUN"))
        result = dict(engine_version="s90-engine/1.4.0", diagnostics=diag, events=[])
        audit.check_route(result, True)
        for changes in (dict(segment_decoder="absent"), dict(route_mode="baseline"), dict(errors=["error"]),
                        dict(stages=dict(diag["stages"], joint="FALLBACK"))):
            with self.assertRaises(ValueError):
                audit.check_route(dict(result, diagnostics=dict(diag, **changes)), True)
        with self.assertRaises(ValueError):
            audit.check_route(dict(result, events=[{"memory_eligible": 1}]), True)

    def test_candidate_file_drift_rejected_before_inference(self):
        with TemporaryDirectory() as directory:
            with patch.object(audit.subprocess, "check_output", return_value=b"changed") as read:
                with self.assertRaises(ValueError):
                    audit.stage_candidate(Path(directory))
                expected = [f"{audit.REVISION}:{name}" for name in audit.probe.REFERENCE_FILES + audit.SEGMENTS]
                self.assertEqual([call.args[0][-1] for call in read.call_args_list], expected)

    def test_archived_evidence_and_frozen_boundaries(self):
        rows, _, base = audit.frozen()
        run = json.loads(audit.RUN.read_bytes())
        evidence = json.loads(audit.AUDIT.read_bytes())
        self.assertEqual(evidence["route_checks_per_arm"], len(rows))
        self.assertEqual(evidence["reference"], audit.probe.REFERENCE)
        self.assertEqual(evidence["revision"], audit.REVISION)
        self.assertEqual(evidence["engine"]["files_sha256"], audit.CANDIDATE)
        self.assertEqual(evidence["prediction_sha256"], run["prediction_sha256"])
        self.assertEqual(evidence["base_prediction_sha256"], base["prediction_sha256"])
        self.assertEqual(evidence["isolated_reads"], dict(base=40, candidate=42))
        self.assertEqual(sum(v["turns"] for v in evidence["activation"].values()), len(rows))
        for name, counts in evidence["family_directions"].items():
            self.assertEqual(sum(counts.values()), len({row["family"] for row in rows}))
            self.assertEqual(sum(v[name + "_delta"] for v in evidence["by_turn_count"].values()),
                             evidence["paired"][name]["delta"])
        for arm, report in (("base", base), ("candidate", run)):
            audit.reconcile(report["overall"], evidence["paired"], arm)
        for key in ("overall", "domains", "conditions"):
            self.assertEqual(evidence["delta"][key], audit.difference(base[key], run[key]))
        for key in ("wrong", "false_alarm", "turn_exact", "strict"):
            for group in ("domains", "conditions"):
                self.assertEqual(sum(v[key] for v in evidence["delta"][group].values()),
                                 evidence["delta"]["overall"][key])

    def test_replay_rejects_drift_and_record_protects_archives(self):
        base = json.loads(audit.probe.BASE.read_bytes())
        run = json.loads(audit.RUN.read_bytes())
        evidence = json.loads(audit.AUDIT.read_bytes())
        with patch.object(audit, "evaluate") as evaluate:
            with self.assertRaises(ValueError):
                audit.audit(record=True)
            evaluate.assert_not_called()
            evaluate.return_value = (base, dict(run, runtime={}), dict(evidence, base_runtime={}))
            self.assertTrue(audit.audit()["reproduced"])
            evaluate.return_value = (base, run, dict(evidence, attribution={}))
            with self.assertRaises(ValueError):
                audit.audit()

    def test_balanced_profile_with_independent_scorers(self):
        report = json.loads(audit.PROFILE.read_bytes())
        evidence = json.loads(audit.AUDIT.read_bytes())
        self.assertEqual(report["freeze_sha256"], audit.FREEZE)
        self.assertEqual(report["dialogues_per_run"], evidence["route_checks_per_arm"])
        self.assertEqual([item["arm"] for item in report["measurements"]],
                         ["base", "candidate", "candidate", "base"])
        for item in report["measurements"]:
            key = "base_prediction_sha256" if item["arm"] == "base" else "prediction_sha256"
            self.assertEqual(item["prediction_sha256"], evidence[key])
            self.assertGreater(item["runtime"]["peak_rss_kib"], 0)
            self.assertEqual(item["runtime"]["warm"]["all"]["n"], report["dialogues_per_run"] - 1)
            self.assertAlmostEqual(report["dialogues_per_run"] / item["evaluator_wall_s"],
                                   item["evaluator_dialogues_per_s"], delta=.001)

    @unittest.skipUnless(os.environ.get("S90_SELECTION16_AUDIT") == "1", "opt-in pinned replay")
    def test_full_reproduction(self):
        self.assertTrue(audit.audit()["reproduced"])


if __name__ == "__main__":
    unittest.main()
