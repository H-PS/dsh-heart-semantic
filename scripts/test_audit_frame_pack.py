from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_frame_pack as study


class PackWitness(TestCase):
    @classmethod
    def setUpClass(cls):
        from s90_lanes.eval.dataset import read_rows
        train = read_rows("train")
        cls.rows = [train[i] for i in (0, 1, 16, 45)]
        cls.raw = [r["turns"] for r in cls.rows]
        cls.parent = study.launch(study.PARENT, cls.raw, 11)
        cls.measured = study.launch("local_mass", cls.raw, 11)

    def test_calibration_and_event_level_upper_bound(self):
        report = study.ledger(self.rows, self.parent, self.measured)
        self.assertEqual([item["id"] for item in report["cases"]], [r["id"] for r in self.rows])
        self.assertEqual(report["removed_wrong"], 7)
        self.assertEqual(report["removed_hit"], 0)
        self.assertEqual(report["removed_predicates"], 4)
        self.assertEqual(report["edges"], 5)
        self.assertGreaterEqual(report["endpoint_wrong"], 7)
        self.assertEqual(report["optimistic_f1"], round(32/(50-report["endpoint_wrong"]), 8))
        self.assertIn("scripts/frame_pack.py", self.measured["reads"])
        self.assertNotIn("s90_lanes/eval/data/train/rows.jsonl", self.measured["reads"])

    def test_no_other_dialogue_can_donate_its_witness(self):
        for key in ("observed", "outputs"):
            bad = deepcopy(self.measured)
            bad[key][1], bad[key][2] = bad[key][2], bad[key][1]
            with self.assertRaises(ValueError):
                study.ledger(self.rows, self.parent, bad)

    def test_missing_edges_relabelled_coordinates_and_changed_assertions_fail(self):
        mutations = [
            lambda r: r["observed"][3]["edges"].pop(),
            lambda r: r["observed"][1]["lost"][0].__setitem__(1, False),
            lambda r: r["outputs"][1]["events"][0].update(factuality="invented"),
            lambda r: r["outputs"][1]["argument_candidates"].reverse(),
            lambda r: r["outputs"][2]["triples"].pop(),
            lambda r: r["stages"].update(pool="b"*64),
        ]
        for mutate in mutations:
            bad = deepcopy(self.measured)
            mutate(bad)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                study.ledger(self.rows, self.parent, bad)

    def test_uncontested_predicate_removed_with_matching_output_still_fails(self):
        bad = deepcopy(self.measured)
        out = bad["outputs"][0]
        p = out["events"].pop()["predicate"]
        out["triples"] = [a for a in out["triples"] if a["predicate"] != p]
        bad["observed"][0]["lost"].append(p)
        with self.assertRaisesRegex(ValueError, "conflict"):
            study.ledger(self.rows, self.parent, bad)

    def test_undeclared_seed_or_gold_input_is_refused(self):
        for arm, seed in (("unknown", 11), ("local_mass", 11.), ("prior", 2)):
            with self.assertRaises(ValueError):
                study.launch(arm, self.raw, seed)
        with self.assertRaisesRegex(ValueError, "raw turns"):
            study.controlled("prior", self.rows)

    def test_bad_trace_prevents_a_report(self):
        with patch.dict(study.os.environ, PYTHONHASHSEED="11"), patch.object(
                study.structural, "trace", return_value=({}, [])):
            with self.assertRaisesRegex(ValueError, "trace"):
                study.controlled("local_mass", self.raw)


class PackProtocol(TestCase):
    def test_one_rotation_per_seed_and_five_arms(self):
        runs = {str(seed): {name: dict(arm=name, seed=seed, order=i)
                            for i, name in enumerate(study.order(seed))} for seed in study.SEEDS}
        self.assertEqual(len(set(next(iter(r)) for r in runs.values())), 3)
        with patch.object(study.ref, "verify_panel_cost") as verify:
            study.verify_runs(runs, [])
            self.assertEqual(verify.call_count, 15)
            for edit in (dict(arm="prior"), dict(order=False), dict(seed=23)):
                bad = deepcopy(runs)
                bad["11"]["external_b"].update(edit)
                with self.assertRaises(ValueError):
                    study.verify_runs(bad, [])
            del runs["47"]["prior"]
            with self.assertRaises(ValueError):
                study.verify_runs(runs, [])

    def test_reference_must_match_all_scores_even_if_total_unchanged(self):
        expected = study.structural.prior()["measurement"]["results"]
        study.verify_reference(expected)
        for name in study.ref.ROUTES:
            bad = deepcopy(expected)
            bad[name]["scores"]["prediction_sha256"] = "e"*64
            with self.assertRaisesRegex(ValueError, "reference"):
                study.verify_reference(bad)

    def test_resource_limit_uses_unrounded_worst_paired_cost_and_width(self):
        runs = {str(seed): {name: dict(performance=dict(cpu_ms_p95=10., cpu_ms_p99=12.,
                                                         peak_rss_bytes=4096))
                            for name in study.ARMS} for seed in study.SEEDS}
        scores = {name: dict(scores={"argument_width_p95": 50}) for name in study.ARMS}
        runs["23"]["local_mass"]["performance"]["cpu_ms_p95"] = 15.000001
        runs["47"]["local_mass"]["performance"]["cpu_ms_p99"] = 24.
        perf = study.resources(scores, runs, "local_mass")
        self.assertFalse(perf["within_limits"])
        self.assertGreater(perf["max_p95_ratio"], 1.5)
        self.assertEqual(perf["max_p99_ratio"], 2.)
        self.assertTrue(study.resources(scores, runs, "prior")["within_limits"])
        scores["prior"]["scores"]["argument_width_p95"] = 76
        self.assertFalse(study.resources(scores, runs, "prior")["within_limits"])

    def test_frozen_cost_digest_required_before_replay(self):
        with patch.object(study, "verify_runs"), self.assertRaisesRegex(ValueError, "digest"):
            study.verify(dict(runs={}, runs_sha256="e"*64), [], {})

    def test_repeated_process_cannot_change_ledger_while_maintaining_totals(self):
        a = dict(counts=10, id="train-001")
        b = dict(counts=10, id="train-002")
        with patch.object(study, "assess", side_effect=[(a, {}), (b, {}), (a, {})]):
            with self.assertRaisesRegex(ValueError, "drift"):
                study.replicate([])
