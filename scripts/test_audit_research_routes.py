from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from s90_lanes.eval.dataset import read_rows
from scripts import audit_research_routes as study


class ResearchIndependence(TestCase):
    @classmethod
    def setUpClass(cls):
        train = read_rows("train")
        cls.rows = [train[i] for i in (0, 60, 145)]
        cls.dialogues = [row["turns"] for row in cls.rows]

    def test_only_turns_are_admitted_by_probe(self):
        for bad in (self.rows, [[dict(self.dialogues[0][0], gold={})]], [], [[]]):
            with self.assertRaises(ValueError):
                study.run_worker("e", bad)
        with self.assertRaises(ValueError):
            study.run_worker("other", self.dialogues)

    def test_training_data_comparison_includes_normalized_turns(self):
        def texts(items):
            return [dict(turns=[dict(text=text) for text in items])]
        self.assertEqual(study.overlap(texts(["Ａ。", "二"]), texts(["a", "三"])),
                         dict(dialogues=0, turns=0, normalized_dialogues=0, normalized_turns=1))
        self.assertEqual(study.overlap(texts(["a"]), texts(["a"])),
                         dict(dialogues=1, turns=1, normalized_dialogues=1, normalized_turns=1))

    def test_baseline_import_is_counted_without_opening_other_baselines(self):
        run = study.launch("external_b", self.dialogues, 11)
        self.assertIn("baselines/__init__.py", run["reads"])
        self.assertIn("baselines/__init__.py", study.files(run["reads"]))
        self.assertEqual(study.summarize(self.rows, run["outputs"])["role_hit"], 6)

    def test_unrelated_models_and_eval_rows_are_not_predictor_inputs(self):
        for path in ("baselines/", "baselines/other.py", "s90_lanes/eval/data/dev/rows.jsonl",
                     "s90_lanes/../scripts/compare_baselines_s90.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                study.files([path])

    def test_research_read_barrier_cannot_be_swallowed(self):
        with patch.object(study.sys, "addaudithook") as install:
            def caught(arm, dialogues):
                hook = install.call_args.args[0]
                for path in (study.FIT, study.ROOT / invalid):
                    try:
                        hook("open", (str(path), "r", 0))
                    except ValueError:
                        pass
                return {}

            for invalid in ("baselines/__init__.py", "s90_lanes/eval/data/dev/rows.jsonl"):
                with self.subTest(invalid=invalid), patch.object(study, "run_worker", side_effect=caught):
                    with self.assertRaisesRegex(ValueError, "unexpected predictor input"):
                        study.isolated("e", self.dialogues)

    def test_score_control_and_input_isolation(self):
        for name, expected in (("e", 2), ("d", 1)):
            with self.subTest(name=name):
                run = study.launch(name, self.dialogues, 11)
                hint = study.launch(name + "_hint", self.dialogues, 11)
                self.assertEqual(run["observed"]["fit"], 1)
                self.assertEqual(run["observed"]["predicate"], 3)
                self.assertGreater(run["observed"]["scored"], 0)
                self.assertEqual(hint["observed"]["scored"], 0)
                self.assertGreater(hint["observed"]["mentions"], 0)
                self.assertEqual(run["observed"]["no_site"], name == "e")
                self.assertEqual(study.summarize(self.rows, run["outputs"])["role_hit"], expected)
                self.assertEqual(study.reference(name, self.rows), run["outputs"])
                self.assertEqual([out["candidates"] for out in run["outputs"]],
                                 [out["candidates"] for out in hint["outputs"]])

    def test_peer_entry_and_external_decoder_are_unavailable_inside_probe(self):
        from s90_integrated import decoder
        from s90_lanes.research import api
        for name, peer in (("d", api.EModel), ("e", api.DModel)):
            original = peer.fit
            with study.instrument(name):
                for function in (peer.fit, peer.decode, peer.score_roles, peer.predicate_candidates,
                                 decoder._run_external_b):
                    with self.assertRaisesRegex(ValueError, "unexpected"):
                        function()
            self.assertIs(peer.fit, original)

    def test_probe_counts_cannot_be_substituted_or_invented(self):
        run = study.launch("e", self.dialogues, 11)
        study.verify_probe("e", run, len(self.rows))
        for update in (dict(fit=True), dict(forbidden=False), dict(scored=0), dict(roles=0),
                       dict(fit_sha256="f"*64), dict(no_site=False), dict(predicate=2)):
            bad = deepcopy(run)
            bad["observed"].update(update)
            with self.assertRaises(ValueError):
                study.verify_probe("e", bad, len(self.rows))
        with self.assertRaises(ValueError):
            study.verify_probe("e_hint", run, len(self.rows))

    def test_runtime_costs_have_positive_finite_fields_and_distinct_arms(self):
        run = study.launch("e", self.dialogues, 11)
        study.verify_cost("e", run, 11, 3)
        for key, value in (("predictor_calls", 3.0), ("peak_rss_bytes", 0),
                           ("cpu_ms_p95", float("nan")), ("cpu_ms_p99", 0.001),
                           ("runtime_fit_pickle_bytes", False)):
            bad = deepcopy(run)
            bad["performance"][key] = value
            with self.assertRaises(ValueError):
                study.verify_cost("e", bad, 11, 3)
        for key, value in (("arm", "d"), ("seed", 47), ("elapsed_ms", -3)):
            with self.assertRaises(ValueError):
                study.verify_cost("e", dict(run, **{key: value}), 11, 3)

    def test_ablation_may_change_roles_but_not_predicate_proposals(self):
        reference = study.launch("e", self.dialogues, 11)["outputs"]
        ablation = deepcopy(reference)
        ablation[0]["candidates"] = []
        with self.assertRaisesRegex(ValueError, "predicate"):
            study.paired(self.rows, reference, ablation)
        self.assertEqual(study.paired(self.rows, reference, reference)["changed"], 0)

    def test_pairing_distinguishes_pool_order_from_changed_role_and_risk(self):
        p, x, y = [1, 0, 1], [0, 0, 1], [1, 1, 2]
        row = dict(family="f", gold=dict(events=[
            dict(predicate=p, roles={"theme": y}, factuality="possible", source="reported")]))
        a = dict(predicate=p, role="theme", span=x)
        b = dict(a, span=y)
        old = dict(events=[dict(predicate=p, factuality="possible", source="reported")],
                   triples=[b], argument_candidates=[a, b], candidates=[p])
        new = dict(old, events=[dict(predicate=p, factuality="asserted", source="speaker",
                                     memory_eligible=True)], triples=[a], argument_candidates=[b, a])
        delta = study.paired([row], [new], [old])
        self.assertEqual(delta["changed_pool"], 0)
        for key in ("lost_hit", "added_wrong", "added_history_error", "added_false_assertion",
                    "added_wrong_matched_source", "added_unsafe_eligibility"):
            self.assertEqual(delta[key], 1)
            self.assertEqual(delta["families"]["f"][key], 1)
        self.assertEqual(delta["added_pool_hit"], 0)
        self.assertEqual(delta["lost_pool_hit"], 0)

    def test_costs_match_turns_length_bands_and_throughput(self):
        run = study.launch("e", self.dialogues, 11)
        study.verify_panel_cost("e", run, 11, self.rows)
        for key, value in (("cpu_by_length", {}), ("resolve_ms", False), ("wall_ms_per_turn", 1e9),
                           ("dialogues_per_wall_second", 0.1), ("cpu_total_ms", True),
                           ("cold_first_call_ms", 1e8), ("extra", 0)):
            bad = deepcopy(run)
            bad["performance"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                study.verify_panel_cost("e", bad, 11, self.rows)

    def test_rotation_and_replay_do_not_accept_a_swapped_or_missing_worker(self):
        costs = {str(seed): {arm: dict(order=i, seed=seed, arm=arm) for i, arm in enumerate(
            study.order(seed))} for seed in study.SEEDS}
        with patch.object(study, "verify_panel_cost") as validate:
            study.verify_runs(costs, self.rows)
            self.assertEqual(validate.call_count, 21)
            for key, value in (("order", False), ("order", 4), ("seed", 47), ("arm", "e")):
                bad = deepcopy(costs)
                bad["11"]["external_b"][key] = value
                with self.subTest(key=key), self.assertRaises(ValueError):
                    study.verify_runs(bad, self.rows)
            del costs["23"]
            with self.assertRaises(ValueError):
                study.verify_runs(costs, self.rows)

    def test_unequal_workers_must_stop_the_report(self):
        first = dict(role_hit=1)
        for second in (dict(role_hit=True), dict(role_hit=1.0), dict(role_hit=0)):
            with patch.object(study, "assess", side_effect=[(first, {}), (second, {})]):
                with self.assertRaisesRegex(ValueError, "drift"):
                    study.replicate(self.rows)

    def test_fitted_identity_is_stable_across_ablation_and_sensitive_to_parameters(self):
        from s90_lanes.research.api import fit_e
        model = fit_e()
        old = study.model_signature(model)
        for arm, seed in (("e", 11), ("e_hint", 47)):
            run = study.launch(arm, self.dialogues, seed)
            self.assertEqual(run["observed"]["model_sha256"], old)
        model.predicate_counts["example"] += 1
        self.assertNotEqual(study.model_signature(model), old)

    def test_nine_role_conditional_denominator_and_missing_eligibility(self):
        pred, other, entity = [1, 0, 1], [1, 2, 3], [0, 0, 1]
        row = dict(gold=dict(events=[dict(predicate=pred, roles={"actor": entity, "location": entity}),
                                     dict(predicate=other, roles={"theme": entity})]))
        result = dict(events=[dict(predicate=pred)],
                      argument_candidates=[dict(predicate=pred, role="location", span=entity),
                                           dict(predicate=other, role="theme", span=entity)])
        counts = study.pool_counts([row], [result])
        self.assertEqual(counts["all"], dict(gold=3, hit=2))
        self.assertEqual(counts["compatible"], dict(gold=2, hit=1))
        self.assertEqual(counts["selected"], dict(gold=2, hit=1))
        self.assertEqual(counts["no_eligibility_field"], 1)

    def test_report_binds_frozen_inputs_and_is_recomputed_instead_of_trusting_the_scores(self):
        inputs = dict(results={"e":dict(reads=[], scores=dict(role_hit=1))})
        with patch.object(study, "verify_runs"), patch.object(study, "assess", return_value=(inputs, {})), \
                patch.object(study, "committed"):
            doc = study.report(self.rows, {}, "1"*40, inputs, {})
            study.verify(doc, self.rows, {})
            for key, value in (("generation_calls", False), ("source_sha256", {}),
                               ("family_isolation", "PASS"), ("source_commit", "invalid"),
                               ("independent_acceptance", "RUN"), ("extra", 99)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    study.verify(dict(doc, **{key: value}), self.rows, {})
            bad = deepcopy(doc)
            bad["measurement"]["results"]["e"]["scores"]["role_hit"] = True
            with self.assertRaises(ValueError):
                study.verify(bad, self.rows, {})
