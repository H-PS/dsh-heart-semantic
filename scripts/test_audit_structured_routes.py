from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.eval.dataset import read_rows
from scripts import audit_structured_routes as study
from scripts import audit_research_routes as reference


class StructuredProbe(TestCase):
    @classmethod
    def setUpClass(cls):
        rows = read_rows("train")
        cls.rows = [rows[i] for i in (0, 60, 145)]
        cls.dialogues = [r["turns"] for r in cls.rows]

    def test_projection_and_trace_measure_the_same_selection(self):
        parent = study.launch(study.PARENT, self.dialogues, 11)
        self.assertEqual(parent["outputs"], reference.launch(study.PARENT, self.dialogues, 11)["outputs"])
        run = study.launch("no_joint", self.dialogues, 11)
        self.assertEqual(run["observed"]["greedy_calls"], 31)
        self.assertEqual(run["stages"], parent["stages"])
        self.assertIn("scripts/structured_controls.py", run["reads"])
        study.validate_control("no_joint", run, parent)
        for stage in ("predicates", "arguments", "context", "options", "pool"):
            changed = deepcopy(run)
            changed["stages"][stage] = "0"*64
            with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "stage"):
                study.validate_control("no_joint", changed, parent)
        for corrupt in (dict(frame_calls=30), dict(greedy_calls=31.), dict(extra=1)):
            changed = deepcopy(run)
            changed["observed"].update(corrupt)
            with self.assertRaisesRegex(ValueError, "calls"):
                study.validate_control("no_joint", changed, parent)

    def test_strict_turns_only_even_in_controls(self):
        with self.assertRaisesRegex(ValueError, "raw turns"):
            study.controlled("no_argument", self.rows)
        for arm, seed in (("missing", 11), ("no_joint", 0), ("no_joint", 11.0)):
            with self.assertRaises(ValueError):
                study.launch(arm, self.dialogues, seed)

    def test_state_probe_blocks_history_and_unverified_projection(self):
        parent = study.launch(study.PARENT, self.dialogues, 23)
        run = study.launch("no_state", self.dialogues, 23)
        study.validate_control("no_state", run, parent)
        for field in ("argument_candidates", "triples"):
            changed = deepcopy(run)
            changed["outputs"][0][field].append(dict(predicate=[1, 2, 3], span=[0, 0, 1], role="theme"))
            with self.assertRaisesRegex(ValueError, "history"):
                study.validate_control("no_state", changed, parent)

    @patch.dict(study.os.environ, PYTHONHASHSEED="11")
    def test_instrumentation_cannot_change_predictions(self):
        with patch.object(study, "trace", return_value=({}, [])):
            with self.assertRaisesRegex(ValueError, "trace"):
                study.controlled("no_joint", self.dialogues)

    def test_unsafe_fusion_is_explicitly_identified(self):
        parent = study.launch(study.PARENT, self.dialogues, 47)
        fusion = study.launch("fusion_bc", self.dialogues, 47)
        study.validate_control("fusion_bc", fusion, parent)
        self.assertEqual(fusion["observed"], dict(b_calls=3, b_votes=1))
        bad = deepcopy(fusion)
        bad["observed"]["b_votes"] = 0
        with self.assertRaisesRegex(ValueError, "vote"):
            study.validate_control("fusion_bc", bad, parent)
        b = reference.launch("external_b", self.dialogues, 47)
        audit = study.vote_effect(self.rows, fusion, b, parent)
        self.assertEqual(audit["votes"], 1)
        self.assertEqual(audit["selected"], 1)
        self.assertEqual(audit["correct"], 0)
        self.assertEqual(audit["added_assertions"], 1)
        bad = deepcopy(b)
        bad["outputs"][0]["events"] = []
        with self.assertRaisesRegex(ValueError, "vote"):
            study.vote_effect(self.rows, fusion, bad, parent)
        self.assertNotEqual(fusion["stages"]["predicates"], parent["stages"]["predicates"])
        self.assertEqual(reference.paired(self.rows, fusion["outputs"], parent["outputs"],
                                          fixed_predicates=False)["added_false_assertion"], 1)


class DevPanel(TestCase):
    def test_reject_relabelled_or_missing_rotation(self):
        rows = [dict(turns=[{}, {}])]
        runs = {str(seed): {name: dict(arm=name, seed=seed, order=i)
                            for i, name in enumerate(study.order(seed))} for seed in study.SEEDS}
        self.assertEqual(len({next(iter(arms)) for arms in runs.values()}), 3)
        with patch.object(reference, "verify_panel_cost") as cost:
            study.verify_runs(runs, rows)
            self.assertEqual(cost.call_count, 33)
            for patch_ in (dict(order=False), dict(arm="fusion_bc"), dict(seed=23)):
                bad = deepcopy(runs)
                bad["11"]["external_b"].update(patch_)
                with self.assertRaises(ValueError):
                    study.verify_runs(bad, rows)
            del runs["47"]["no_joint"]
            with self.assertRaises(ValueError):
                study.verify_runs(runs, rows)

    def test_prior_comparison_checks_scores_and_exact_projection(self):
        import json
        baseline = json.loads(reference.OUTPUT.read_bytes())
        results = {k: baseline["measurement"]["results"][k] for k in study.REFERENCES}
        study.verify_reference(results)
        for name in study.REFERENCES:
            for key, value in (("prediction_sha256", "0"*64), ("role_hit", False)):
                bad = deepcopy(results)
                bad[name]["scores"][key] = value
                with self.assertRaisesRegex(ValueError, "reference"):
                    study.verify_reference(bad)

    def test_leave_one_out_uses_counts_and_omits_whole_families(self):
        totals = {"a": dict(role_hit=2, role_predicted=2, control_hit=0, control_predicted=0, role_gold=2),
                  "b": dict(role_hit=1, role_predicted=3, control_hit=2, control_predicted=2, role_gold=2),
                  "c": dict(role_hit=0, role_predicted=1, control_hit=0, control_predicted=0, role_gold=0)}
        result = study.effect(dict(families=totals))
        self.assertEqual(result["improved"], 1)
        self.assertEqual(result["declined"], 1)
        self.assertAlmostEqual(result["excluded"]["a"], 2/6 - 1)
        self.assertAlmostEqual(result["excluded"]["b"], 4/5)
        self.assertAlmostEqual(result["excluded"]["c"], 6/9 - 4/6)

    def test_reject_changed_costs_or_unverified_decision(self):
        common = dict(results={"e": dict(reads=[], scores=dict(role_hit=1))})
        with patch.object(study, "verify_runs"), patch.object(study, "assess", return_value=(common, {})), \
                patch.object(reference, "committed"), patch.object(study, "verify_reference"):
            rows, checks = reference.inputs()
            doc = study.report(rows, checks, "1"*40, common, {})
            study.verify(doc, rows, checks)
            self.assertEqual(doc["fusion_status"], "REJECTED_TRAIN")
            self.assertIn("scripts/audit_structured_routes.py", doc["source_sha256"])
            for key, value in (("generation_calls", False), ("fusion_status", "PASS"),
                               ("independent_acceptance", "RUN"), ("source_sha256", {}),
                               ("runs", {"47": {}}), ("extra", 99)):
                with self.assertRaises(ValueError):
                    study.verify(dict(doc, **{key: value}), rows, checks)

    def test_mismatch_in_repeated_trace_stops_publication(self):
        with patch.object(study, "assess", side_effect=[(dict(pool=1), {}), (dict(pool=True), {})]):
            with self.assertRaisesRegex(ValueError, "drift"):
                study.replicate([])
