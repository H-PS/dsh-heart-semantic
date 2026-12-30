import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from sem_eval_lab import factorial, matrix, panel, report, trial as isolation
from sem_eval_lab.attribution import role_effect
from sem_eval_lab.trial import Lane, MergeConflict, trial
from sem_eval_lab.lab import assess, compare_scores, summarize_deltas


class TestLabHelpers(unittest.TestCase):
    def test_summarize_deltas(self):
        res = summarize_deltas({"f1": 0.2, "r": 0.3}, {"f1": 0.25, "r": 0.25})
        self.assertAlmostEqual(res["f1"]["delta"], 0.05, places=5)
        self.assertAlmostEqual(res["r"]["delta"], -0.05, places=5)

    def test_missing_metric_is_not_zero(self):
        result = summarize_deltas({"recall": None}, {"recall": 0, "f1": 0.7})
        self.assertIsNone(result["recall"]["delta"])
        self.assertIsNone(result["f1"]["baseline"])
        self.assertIsNone(result["f1"]["delta"])
        for bad in (True, float("inf"), float("nan"), "0.1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize_deltas({"f1": bad}, {"f1": 0.5})


class TestPairedScores(unittest.TestCase):
    def setUp(self):
        self.p = [1, 0, 1]
        self.row = dict(id="dev", domain="qa", turns=[
            dict(speaker="a", text="🎈我和他"), dict(speaker="b", text="看书")],
            gold=dict(events=[dict(predicate=self.p, roles={"actor": [0, 2, 3], "theme": [1, 1, 2]},
                                   factuality="asserted", source="speaker")]))
        self.actor = dict(predicate=self.p, role="actor", span=[0, 2, 3])
        self.theme = dict(predicate=self.p, role="theme", span=[1, 1, 2])

    def arm(self, selected=(), pool=(), proposed=True, found=True):
        events = [dict(predicate=self.p, arguments=list(selected), source="speaker")] if found else []
        output = dict(events=events, triples=list(selected), argument_candidates=list(pool),
                      candidates=[dict(predicate=self.p)] if proposed else [])
        return assess([self.row], [output])

    def test_equal_net_score_can_hide_history_loss(self):
        before = self.arm([self.actor], [self.actor])
        after = self.arm([self.theme], [self.actor, self.theme])
        comparison = compare_scores(before, after)
        self.assertEqual(comparison["metrics"]["role_f1"]["delta"], 0)
        self.assertEqual(comparison["metrics"]["historical_role_recall"]["delta"], -1)
        self.assertEqual(comparison["role_moves"], {"hit": {"wrong_choice": 1}, "no_argument": {"hit": 1}})
        self.assertEqual(report._hit_changes(comparison["role_moves"]), "1/1")
        self.assertEqual(comparison["role_misses"]["wrong_choice"]["delta"], 1)
        self.assertEqual(comparison["role_misses"]["no_argument"]["delta"], -1)
        self.assertEqual(comparison["by_domain"]["qa"]["delta"], 0)
        self.assertEqual(comparison["by_role"]["actor"]["delta"], -1)
        self.assertEqual(comparison["history"]["exact"], dict(baseline=1, candidate=0, delta=-1))

    def test_role_effect_is_exact_symmetric_and_excludes_miss_migrations(self):
        wrong = dict(self.actor, span=[1, 0, 1])
        old = self.arm([wrong], [self.actor])
        new = self.arm([self.actor])
        effect = role_effect(json.loads(json.dumps(old)), new)
        # One direct repair and one FP removal, with the other gold role still missing.
        self.assertEqual(effect["denominator"], 9)
        self.assertEqual(effect["misses"]["wrong_choice"]["numerator"], 5)
        self.assertEqual(effect["extras"]["wrong_turn"]["numerator"], 1)
        self.assertEqual(effect["delta"], 2 / 3)
        self.assertEqual(role_effect(new, old)["delta"], -effect["delta"])
        self.assertEqual(effect["details"], [
            dict(action="removed", bucket="wrong_turn", domain="qa", role="actor",
                 scope="local", shared_predicate=True, count=1),
            dict(action="repaired", bucket="wrong_choice", domain="qa", role="actor",
                 scope="history", shared_predicate=None, count=1)])
        no_predicate = self.arm(found=False, proposed=False)
        migrated = role_effect(no_predicate, new)
        self.assertEqual(migrated["misses"]["no_candidate"]["repaired"], 1)
        self.assertEqual(migrated["misses"]["no_argument"]["lost"], 0)
        self.assertEqual(len(migrated["details"]), 1)

    def test_same_net_counts_keep_swapped_errors_and_loss_location(self):
        left = self.arm([self.actor, dict(self.theme, role="location")])
        right = self.arm([self.theme, dict(self.actor, role="location")], [self.actor])
        result = role_effect(left, right)
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["extras"]["absent_label"],
                         dict(removed=1, added=1, numerator=0, contribution=0))
        self.assertEqual(result["misses"]["no_argument"]["contribution"], 3 / 8)
        self.assertEqual(result["misses"]["wrong_choice"]["contribution"], -3 / 8)
        self.assertEqual([(d["action"], d["scope"]) for d in result["details"]],
                         [("added", "history"), ("lost", "history"), ("removed", "local"),
                          ("repaired", "local")])
        self.assertFalse(role_effect(left, left)["details"])

    def test_negative_only_zero_denominator_and_extra_on_new_predicate(self):
        row = dict(self.row, gold=dict(events=[]))
        before = assess([row], [dict(events=[], triples=[])])
        after = assess([row], [dict(events=[dict(predicate=self.p, arguments=[self.actor])],
                                    triples=[self.actor])])
        effect = role_effect(before, after)
        self.assertEqual(effect["delta"], 0)
        self.assertEqual(effect["extras"]["negative"]["added"], 1)
        self.assertFalse(effect["details"][0]["shared_predicate"])
        self.assertEqual(role_effect(after, before)["delta"], 0)

    def test_role_effect_requires_matching_gold_and_reconciled_counts(self):
        before, after = self.arm(), self.arm([dict(self.theme, role="location")])
        after["binding_trace"]["gold"].reverse()
        with self.assertRaisesRegex(ValueError, "inputs"):
            role_effect(before, after)
        after["binding_trace"]["gold"].reverse()
        after["binding_trace"]["extras"].clear()
        with self.assertRaisesRegex(ValueError, "frozen"):
            role_effect(before, after)
        with patch.dict(before["metrics"], role_f1=0.5), self.assertRaisesRegex(ValueError, "frozen"):
            role_effect(before, before)

    def test_report_distinguishes_miss_migration_from_direct_loss_or_new_extra(self):
        old = self.arm(found=False)
        new = self.arm([self.actor])
        diff = dict(compare_scores(old, new), role_effect=role_effect(old, new))
        rendered = "\n".join(report._bucket_table(diff))
        self.assertIn("not_selected → no_argument 共 1 个", rendered)
        self.assertIn("没有丢失角色命中或新增角色误报", rendered)
        wrong = self.arm([dict(self.actor, span=[1, 0, 1])], [self.actor])
        diff = dict(compare_scores(new, wrong), role_effect=role_effect(new, wrong))
        rendered = "\n".join(report._bucket_table(diff))
        self.assertIn("丢失命中 | wrong_choice | qa | actor | 跨轮", rendered)
        self.assertIn("新增误报 | wrong_turn | qa | actor | 本轮 | 是 | 1", rendered)
        self.assertIn("合计 -6/9", rendered)

    def test_equal_grant_totals_can_hide_transfer_and_changed_support(self):
        p, other = self.p, [1, 1, 2]
        rows = [dict(self.row, id=str(i)) for i in range(3)]
        for row in rows:
            row["gold"]["events"][0]["memory_eligible"] = True

        def prediction(predicate, args=(), source="speaker", span=None):
            event = dict(predicate=predicate, arguments=list(args), source=source, memory_eligible=True)
            if span:
                event["source_span"] = span
            return dict(events=[event], triples=list(args))

        old = assess(rows, [prediction(other), prediction(p), prediction(p, [self.actor], "reported", [0, 2, 3])])
        new = assess(rows, [prediction(p), prediction(other), prediction(p, [self.theme], "reported", [0, 3, 4])])
        self.assertEqual(old["eligibility"], new["eligibility"])
        changed = compare_scores(old, new)["grant_changes"]
        swapped = dict(retained=1, wrong_predicate=1)
        self.assertEqual(changed, dict(added=swapped, removed=swapped, kept=1, roles_changed=1, source_changed=1))
        self.assertEqual(compare_scores(old, old)["grant_changes"],
                         dict(added={}, removed={}, kept=3, roles_changed=0, source_changed=0))

    def test_attribute_matching_separates_missing_predicates_from_repairs(self):
        first, second, third = [0, 2, 3], [0, 3, 4], self.p
        events = [dict(predicate=p, roles={}, source="reported", source_span=[0, 0, 2],
                       factuality="asserted", negated=False) for p in (second, first, third)]
        row = dict(self.row, gold=dict(events=events))

        def score(*found):
            return assess([row], [dict(events=list(found), triples=[])])

        left = score(dict(predicate=third, arguments=[], source="speaker", negated=0),
                     dict(predicate=second, arguments=[], source="reported", source_span=[0, 0, 2]))
        right = score(dict(predicate=first, arguments=[], source="reported", source_span=[0, 0, 2]),
                      dict(predicate=third, arguments=[], source="reported", source_span=[0, 0, 2],
                           status="asserted", negated=False),
                      dict(predicate=second, arguments=[], source="speaker", source_span=[0, 2, 3]))
        change = compare_scores(left, right)["attribute_changes"]
        self.assertEqual(change["source_span"], dict(
            labelled=3, both_selected=2, corrected=1, regressed=1,
            moves={"missing": {"hit": 1}, "hit": {"wrong": 1}, "no_predicate": {"hit": 1}}))
        self.assertEqual(change["source"]["corrected"], 1)
        self.assertEqual(change["source"]["regressed"], 1)
        self.assertEqual(change["quoted"]["moves"], {
            "missing": {"hit": 1}, "hit": {"missing": 1}, "no_predicate": {"hit": 1}})
        self.assertEqual(change["negated"]["moves"]["wrong"], {"hit": 1})
        self.assertEqual(change["factuality"]["corrected"], 1)
        self.assertEqual(change["hypothetical"]["labelled"], 0)
        self.assertIsNone(left["metrics"]["hypothetical_accuracy"])

    def test_misaligned_or_inconsistent_attribute_vectors_fail(self):
        left, right = self.arm(), self.arm()
        right["attribute_outcomes"]["source"].clear()
        with self.assertRaises(ValueError):
            compare_scores(left, right)
        del right["attribute_outcomes"]["source"]
        with self.assertRaisesRegex(ValueError, "fields"):
            compare_scores(left, right)
        with patch("sem_eval_lab.lab.recompute.cross_check",
                   return_value=dict(left["metrics"], source_accuracy=0.0)):
            with self.assertRaisesRegex(ValueError, "source: paired"):
                self.arm()

    def test_candidate_gain_is_not_an_extra_hit(self):
        no_pool = self.arm(proposed=False, found=False)
        refused = self.arm(found=False)
        comparison = compare_scores(no_pool, refused)
        self.assertEqual(comparison["role_moves"], {"no_candidate": {"not_selected": 2}})
        self.assertEqual(comparison["metrics"]["role_hit"]["delta"], 0)
        self.assertEqual(compare_scores(refused, self.arm())["attribute_misses"]["source"]["delta"], -1)

    def test_equal_size_pool_can_exchange_gold_roles_without_changing_selection(self):
        old = self.arm([self.actor], [self.actor, self.actor])
        new = self.arm([self.actor], [self.theme])
        self.assertEqual(old["pool_sizes"], dict(predicate=1, argument=1))
        diff = compare_scores(old, new)
        self.assertEqual(diff["pool_changes"]["selection_changed"], 0)
        self.assertEqual(diff["pool_changes"]["argument"], dict(
            changed=1, equal_size_changes=1, changed_without_selection=1, size_delta=0, gained=1, lost=1))
        self.assertEqual(diff["strict_moves"], {"missing": {"missing": 1}})
        self.assertEqual(diff["metrics"]["argument_oracle_coverage"]["delta"], 0)
        new["pools"]["argument"]["reachable"].pop()
        with self.assertRaises(ValueError):
            compare_scores(old, new)

    def test_distinguish_empty_pool_from_unreported_pool_and_ignore_order(self):
        absent = assess([self.row], [dict(events=[], triples=[])])
        empty = self.arm(proposed=False, found=False)
        self.assertIsNone(absent["pool_sizes"]["argument"])
        self.assertIsNone(compare_scores(absent, empty)["pool_changes"]["argument"])
        old = self.arm([self.actor, self.theme], [self.actor, self.theme])
        new = self.arm([self.theme, self.actor], [self.theme, self.actor])
        changes = compare_scores(old, new)["pool_changes"]
        self.assertEqual(changes["argument"]["changed"], 0)
        self.assertEqual(changes["selection_changed"], 0)
        diff = compare_scores(empty, old)
        self.assertEqual(diff["pool_changes"]["predicate"]["gained"], 1)
        self.assertEqual(diff["pool_changes"]["argument"]["gained"], 2)
        self.assertEqual(diff["strict_moves"], {"not_selected": {"hit": 1}})
        text = report._pool_table([dict(diff, before="previous/run", after="ABCD/run", same_projection=False)])
        self.assertIn("+2 / 1 / 0 / 2 / 0", text[-1])

    def test_strict_events_separate_extra_roles_from_wrong_bindings(self):
        wrong = dict(self.actor, span=[0, 3, 4])
        extra = dict(self.actor, role="location")
        original = self.arm([self.actor, self.theme])
        for selected, failure in (([self.actor, self.theme, extra], "extra"),
                                  ([wrong, self.theme], "missing_and_extra"),
                                  ([], "missing")):
            with self.subTest(failure=failure):
                diff = compare_scores(original, self.arm(selected))
                self.assertEqual(diff["strict_moves"], {"hit": {failure: 1}})
                self.assertEqual(diff["pool_changes"]["selection_changed"], 1)
        for field in ("strict_complete_event_accuracy", "predicate_candidates_hit", "argument_oracle_hit"):
            with self.subTest(field=field), patch("sem_eval_lab.lab.recompute.cross_check",
                    return_value={**original["metrics"], field: 3}), self.assertRaisesRegex(ValueError, "scorer"):
                self.arm([self.actor, self.theme])

    def test_false_positives_are_disjoint_even_with_no_gold_dialogues(self):
        roles = [dict(self.actor, span=[1, 1, 2]), dict(self.theme, span=[1, 0, 1]),
                 dict(self.theme, role="location")]
        extra = dict(self.actor, predicate=[0, 2, 3])
        found = dict(predicate=self.p, arguments=roles)
        spurious = dict(predicate=extra["predicate"], arguments=[extra])
        negative = dict(self.row, id="empty", gold=dict(events=[]))
        arm = assess([self.row, negative], [dict(events=[found, spurious], triples=roles + [extra]),
                                           dict(events=[spurious], triples=[extra])])
        self.assertEqual(arm["false_positives"], dict(negative=1, wrong_predicate=1, absent_label=1,
                                                      wrong_turn=1, wrong_span=1))
        self.assertEqual(arm["metrics"]["role_predicted"], 5)
        self.assertEqual(arm["metrics"]["role_hit"], 0)
        self.assertIsNone(compare_scores(arm, arm)["family_effect"])

    def test_status_and_source_location_have_separate_denominators(self):
        gold = dict(predicate=self.p, roles={}, factuality="asserted", source_span=[0, 0, 3])
        row = dict(self.row, gold=dict(events=[gold]))
        event = dict(predicate=self.p, arguments=[], status="unknown", factuality="asserted")
        missing = assess([row], [dict(events=[], triples=[])])
        for span, key in (([0, 0, 2], "overlap"), ([0, 3, 4], "disjoint"),
                          ([1, 0, 1], "other_turn"), (None, "missing")):
            with self.subTest(key=key):
                found = dict(event, source_span=span)
                arm = assess([row], [dict(events=[found], triples=[])])
                self.assertEqual(arm["source_spans"][key], 1)
                comparison = compare_scores(missing, arm)
                self.assertEqual(comparison["source_spans"]["no_predicate"]["delta"], -1)
                self.assertEqual(comparison["source_spans"][key]["delta"], 1)
                self.assertEqual(arm["metrics"]["matched_status_accuracy"], 0)
                self.assertEqual(arm["metrics"]["factuality_accuracy"], 1)
                self.assertEqual(comparison["attribute_changes"]["matched_status"]["both_selected"], 0)

    def test_family_effect_removes_whole_families_and_keeps_empty_groups_visible(self):
        rows = [dict(self.row, id=str(i), family=family)
                for i, family in enumerate(("same", "same", "different"))]
        rows.append(dict(self.row, family="negative", id="empty", gold=dict(events=[])))
        hit = dict(events=[dict(predicate=self.p, arguments=[self.actor, self.theme])],
                   triples=[self.actor, self.theme])
        empty = dict(events=[], triples=[])
        before = assess(rows, [empty, empty, hit, empty])
        after = assess(rows, [hit, hit, empty, empty])
        paired = compare_scores(json.loads(json.dumps(before)), json.loads(json.dumps(after)))
        self.assertGreater(paired["metrics"]["role_f1"]["delta"], 0)
        self.assertEqual(paired["family_effect"], dict(improved=1, regressed=1, unchanged=0, no_gold=1,
                                                       leave_one_out_min=-1.0, leave_one_out_max=1.0))
        one = assess(rows[:2], [hit, empty])
        self.assertIsNone(compare_scores(one, one)["family_effect"]["leave_one_out_min"])
        before["family_counts"][0]["gold"] -= 1
        with self.assertRaisesRegex(ValueError, "family gold"):
            compare_scores(before, after)

    def test_reject_empty_partial_or_inconsistent_predictions(self):
        with self.assertRaises(ValueError):
            assess([], [])
        with self.assertRaises(ValueError):
            assess([self.row], [])
        with self.assertRaises(ValueError):
            assess([self.row], [dict(events=[], triples=[self.actor])])
        with self.assertRaises(ValueError):
            compare_scores(self.arm(), assess([dict(self.row, id="other")],
                                              [dict(events=[], triples=[])]))


class TestPanel(unittest.TestCase):
    def test_engine_controls_use_one_pipeline_and_reject_fallback_or_ignored_switch(self):
        turns = [dict(speaker="a", text="我去了")]
        diag = dict(selected="candidate", predicate_decoder="rank:competition",
                    segment_decoder="rank:segment-empty", role_decoder="rank:role-v3",
                    stages=dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN"))
        for key, control in ((panel.RANKED, panel.ranked_control), (panel.BOUNDARIES, panel.boundary_control)):
            refine = key == panel.BOUNDARIES
            good, other = (dict(diag, boundary_frames=0), diag) if refine else (diag, dict(diag, boundary_frames=0))
            with self.subTest(key=key), patch("s90_lanes.integration.api._pipeline") as pipeline:
                pipeline.return_value = dict(diagnostics=good)
                self.assertIs(control(turns), pipeline.return_value)
                pipeline.assert_called_once_with(turns, selected_label="candidate", refine_frames=refine,
                                                 bind_slots=False)
                self.assertEqual(panel._spec(key), ("sem_eval_lab.panel:" + control.__name__, None,
                                                    panel._spec("s90-engine")[2]))
                for bad in (other, dict(good, errors={"joint": "error"}), dict(good, role_decoder="other")):
                    pipeline.return_value = dict(diagnostics=bad)
                    with self.assertRaisesRegex(ValueError, "control"):
                        control(turns)

    def test_default_facade_calls_without_config_and_rejects_mixed_routes(self):
        turns = [dict(speaker="a", text="去吗")]
        stages = dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "NOT_RUN")
        diag = dict(selected="s90_integrated", route_mode="baseline",
                    stages=dict(stages, s90_integrated="RUN"),
                    integration=dict(primary_route="external_b", shadows=[]))
        result = dict(diagnostics=diag)
        with patch("s90_lanes.integration.analyze_dialogue", return_value=result) as api:
            self.assertIs(panel.facade_default(turns), result)
            api.assert_called_once_with(turns)
            for change in (dict(selected="empty"), dict(route_mode="candidate"),
                           dict(errors={"eligibility": "failure"}), dict(stages=stages),
                           dict(integration=dict(diag["integration"], shadows=["shadow"]))):
                api.return_value = dict(diagnostics=dict(diag, **change))
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, "facade"):
                    panel.facade_default(turns)
            api.return_value = result
            api.side_effect = lambda rows: rows.clear() or result
            with self.assertRaisesRegex(ValueError, "facade"):
                panel.facade_default(turns)
        spec = panel._spec(panel.FACADE)
        self.assertIsNone(spec[1])
        self.assertEqual(spec[2], panel._spec("external_b")[2])

    def test_revalidated_grants_need_positive_upstream_evidence_and_the_same_binding(self):
        from copy import deepcopy

        aspect = [[0, 2, 3]]
        arg = dict(role="actor", span=[0, 0, 1])
        prior = dict(predicate=[0, 1, 2], arguments=[arg], memory_eligible=True, unresolved=False,
                     source="speaker", status="asserted", factuality="asserted", quoted=False,
                     negated=False, hypothetical=False, attribution=dict(evidence=dict(aspect=aspect)))
        support = dict(subject=dict(relation="self", basis="role", span=arg["span"]),
                       stance="affirmed", polarity="positive", modality="actual", evidence=dict(aspect=aspect))
        projected = dict(events=[dict(prior, support=support)], diagnostics=dict(memory_eligible_events=1))
        upstream = dict(events=[prior])
        self.assertTrue(panel._grants_preserved(upstream, projected))
        for change in (dict(memory_eligible=False), dict(memory_eligible=1), dict(quoted=True),
                       dict(unresolved=True), dict(source="reported"), dict(attribution={}),
                       dict(arguments=[dict(arg, role="theme")]), dict(retracted=True)):
            with self.subTest(change=change):
                self.assertFalse(panel._grants_preserved(dict(events=[dict(prior, **change)]), projected))
        for diag in ({}, dict(memory_eligible_events=True), dict(memory_eligible_events=0)):
            self.assertFalse(panel._grants_preserved(upstream, dict(projected, diagnostics=diag)))
        invalid = deepcopy(projected)
        invalid["events"][0]["support"]["subject"]["relation"] = "other"
        self.assertFalse(panel._grants_preserved(upstream, invalid))
        self.assertEqual(panel._spec(panel.ENGINE_PROJECTION)[2], panel._spec("s90-engine")[2])

    def test_projection_must_not_mutate_the_original_to_manufacture_a_grant(self):
        turns = [dict(speaker="甲", text="我买了茶。")]
        raw = dict(events=[], candidates=[], diagnostics=dict(route="boundary-integrated"))

        def mutate(clean, decoded):
            decoded["diagnostics"]["changed"] = True
            return dict(decoded, diagnostics=dict(mode="candidate", upstream_route="boundary-integrated",
                                                   upstream=decoded["diagnostics"], extra_generative_calls=0))

        with patch("s90_lanes.integration.project_decoded", side_effect=mutate, create=True):
            with self.assertRaisesRegex(ValueError, "invalid projection"):
                panel._project_once(turns, lambda clean: raw, "boundary-integrated")

    def test_engine_projection_keeps_read_only_consumer_views_and_checks_degradation(self):
        turns = [dict(speaker="甲", text="我买了茶。")]
        stages = dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")
        diag = dict(route="s90-engine", selected="candidate", stages=stages)
        views = Mock()
        views.__deepcopy__ = Mock(side_effect=TypeError("read-only"))
        raw = dict(diagnostics=diag, events=[], candidates=[], consumer_views=views)
        projected = dict(events=[], candidates=[], diagnostics=dict(
            upstream_route="s90-engine", upstream=diag, mode="candidate", extra_generative_calls=0))
        with patch("s90_integrated.decoder.decode_dialogue", return_value=raw) as decode, \
                patch("s90_lanes.eval.worker._check_history") as history, \
                patch("s90_lanes.eval.worker._check_scope") as scope, \
                patch("s90_lanes.integration.project_decoded", create=True, return_value=projected) as project:
            self.assertEqual(panel.engine_joint(turns), projected)
            decode.assert_called_once_with(turns, route="s90-engine")
            project.assert_called_once_with(turns, raw)
            views.__deepcopy__.assert_not_called()
            history.assert_called_once_with("s90-engine", raw)
            scope.assert_called_once_with("s90-engine", raw, turns)
            diag["selected"] = "fallback"
            with self.assertRaisesRegex(ValueError, "degraded engine"):
                panel.engine_joint(turns)
            project.assert_called_once()

    def test_eligibility_counts_do_not_turn_absent_labels_into_false_claims(self):
        rows = []
        outputs = []
        for index, value in enumerate((True, False, None, "unmatched")):
            event = dict(predicate=[0, 0, 1], roles={})
            if type(value) is bool:
                event["memory_eligible"] = value
            rows.append(dict(id=str(index), domain="daily", turns=[dict(speaker="甲", text="来")],
                             gold=dict(events=[] if value == "unmatched" else [event])))
            outputs.append(dict(events=[dict(predicate=[0, 0, 1], memory_eligible=True, arguments=[])],
                                triples=[]))
        arm = assess(rows, outputs)
        self.assertEqual(arm["eligibility"], dict(positive=1, retained=1, false_positive=1,
                                                  unlabelled=1, wrong_predicate=1))
        self.assertEqual(arm["metrics"]["attribute_misses"]["memory_eligible"], 1)

    def test_chained_binding_preserves_alternatives_order_independently_and_projects_once(self):
        turns = [dict(speaker="甲", text="🎈买茶")]
        pool = [dict(span=[0, 2, 4], score=.3, kind="state", evidence=["fusion:alternative"]),
                dict(span=[0, 2, 3], score=.7, kind="explicit", evidence=["cue"])]
        candidates = [dict(predicate=p["span"], confidence=p["score"], kind=p["kind"],
                           evidence=p["evidence"]) for p in reversed(pool)]
        diag = dict(route="joint-evidence-aligned", predicate_source="supplied")
        bound = dict(candidates=candidates, diagnostics=diag, events=[], argument_candidates=[], triples=[])
        projected = dict(bound, diagnostics=dict(upstream_route=diag["route"], upstream=diag,
                                                 mode="candidate", extra_generative_calls=0))
        with patch("s90_lanes.predicate.predict_candidates", return_value=pool) as propose, \
                patch("s90_lanes.joint.bind_roles", create=True, return_value=bound) as bind, \
                patch("s90_lanes.integration.project_decoded", create=True, return_value=projected) as project:
            self.assertEqual(panel.boundary_bind_joint(turns), projected)
            propose.assert_called_once_with(turns, route="boundary-integrated")
            bind.assert_called_once_with(turns, candidates=pool)
            project.assert_called_once_with(turns, bound)
            self.assertEqual(pool[0]["evidence"], ["fusion:alternative"])
        for key in panel.CHAIN:
            self.assertEqual(panel._spec(key)[2], panel._spec("C-candidates")[2] + panel._spec("B-bind")[2])

    def test_chain_rejects_unavailable_or_modified_proposals_and_unsupplied_events(self):
        turns = [dict(speaker="甲", text="买茶")]
        item = dict(span=[0, 0, 1], score=.5, kind="state", evidence=["cue"])
        candidate = dict(predicate=item["span"], confidence=.5, kind="state", evidence=["cue"])
        diag = dict(route="joint-evidence-aligned", predicate_source="supplied")
        empty = dict(candidates=[], events=[], argument_candidates=[], triples=[], diagnostics=diag)
        with patch("s90_lanes.predicate.predict_candidates", return_value=None) as propose, \
                patch("s90_lanes.joint.bind_roles", create=True, return_value=empty) as bind:
            with self.assertRaisesRegex(ValueError, "missing boundary"):
                panel.boundary_bind(turns)
            bind.assert_not_called()
            propose.return_value = []
            self.assertEqual(panel.boundary_bind(turns), empty)
            bind.assert_called_once_with(turns, candidates=[])
            propose.return_value = [item]
            for bad in (empty, dict(empty, candidates=[dict(candidate, evidence=[])]),
                        dict(empty, candidates=[candidate], events=[dict(predicate=[0, 1, 2])]),
                        dict(empty, candidates=[candidate], diagnostics=dict(diag, predicate_source="other"))):
                bind.return_value = bad
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "lineage"):
                    panel.boundary_bind(turns)

            def mutate(clean, candidates):
                candidates[0]["evidence"].clear()
                return dict(empty, candidates=[dict(candidate, evidence=[])])

            bind.side_effect = mutate
            with self.assertRaisesRegex(ValueError, "lineage"):
                panel.boundary_bind(turns)

    def test_boundary_candidate_adapter_preserves_one_search_and_contract_shape(self):
        turns = [dict(speaker="a", text="🎈买茶")]
        raw = [dict(span=[0, 2, 3], score=0.72, kind="explicit", evidence=["lex:买"])]
        original = json.loads(json.dumps(turns, ensure_ascii=False))
        with patch("s90_lanes.predicate.predict_candidates", create=True,
                   return_value=raw) as propose:
            result = panel.boundary_candidates(turns)
        propose.assert_called_once_with(turns, route="boundary-integrated")
        self.assertEqual(turns, original)
        self.assertEqual(result["events"], [])
        self.assertEqual(result["triples"], [])
        self.assertEqual(result["candidates"][0]["predicate"], [0, 2, 3])
        self.assertEqual(result["candidates"][0]["confidence"], 0.72)
        self.assertEqual(result["candidates"][0]["status"], "candidate")
        self.assertTrue(result["diagnostics"]["candidate_only"])

    def test_single_decode_preserves_decisions_and_reconstructs_only_verified_aspect(self):
        turns = [dict(speaker="a", text="🍵我买了茶。")]
        predicate = [0, 3, 4]
        claim = dict(evidence=dict(aspect=[[0, 4, 5]]), cues=dict(question=False))
        event = dict(predicate=predicate, attribution=claim, factuality="unknown", memory_eligible=False)
        route = "joint-evidence-aligned"
        raw = dict(diagnostics=dict(route=route), events=[event], candidates=[dict(predicate=predicate)])
        upstream = Mock(return_value=raw)
        projected = dict(raw, diagnostics=dict(mode="candidate", upstream_route=route,
                                               upstream=raw["diagnostics"], extra_generative_calls=0))
        with patch("s90_lanes.integration.project_decoded", create=True, return_value=projected) as project:
            self.assertIs(panel._project_once(turns, upstream, route), projected)
            upstream.assert_called_once_with(turns)
            project.assert_called_once()
            supplied = project.call_args.args[1]["events"][0]
            self.assertEqual(supplied["attribution"]["cues"], dict(question=False, aspect="perfective"))
            self.assertEqual(supplied["attribution"]["evidence"], claim["evidence"])
            self.assertEqual(supplied["factuality"], "unknown")
            self.assertEqual(claim["cues"], dict(question=False))
            claim["evidence"]["aspect"] = [[0, 3, 4]]
            with self.assertRaisesRegex(ValueError, "unverified upstream"):
                panel._project_once(turns, upstream, route)
            project.assert_called_once()
            claim["cues"]["aspect"] = "intention"
            self.assertEqual(panel._with_aspect_cues(turns, raw), raw)

    def test_projected_routes_keep_upstream_weights_and_fail_on_drift(self):
        for key in panel.PROJECTED:
            self.assertEqual(panel._spec(key)[2], panel._spec(key.split("+")[0])[2])
        turns = [dict(speaker="a", text="买茶")]
        event = dict(predicate=[0, 0, 1], memory_eligible=False)
        raw = dict(diagnostics=dict(route="boundary-integrated"), candidates=[], events=[event])
        trace = dict(mode="candidate", upstream_route="boundary-integrated",
                     upstream=raw["diagnostics"], extra_generative_calls=0)
        result = dict(raw, diagnostics=trace)
        with patch("s90_lanes.integration.project_decoded", create=True) as project:
            with self.assertRaisesRegex(ValueError, "unexpected upstream"):
                panel._project_once(turns, lambda clean: raw, "joint-evidence-aligned")
            project.assert_not_called()
        for bad in (dict(result, events=[]), dict(result, candidates=[event]),
                    dict(result, diagnostics=dict(trace, upstream_route="other")),
                    dict(result, diagnostics=dict(trace, extra_generative_calls=False)),
                    dict(result, diagnostics=dict(trace, extra_generative_calls=1)),
                    dict(result, events=[dict(event, memory_eligible=True)])):
            with self.subTest(bad=bad), patch("s90_lanes.integration.project_decoded",
                                             create=True, return_value=bad):
                with self.assertRaisesRegex(ValueError, "invalid projection"):
                    panel._project_once(turns, lambda clean: raw, "boundary-integrated")

    def test_no_partial_output_or_wrong_budget(self):
        rows = [dict(id="dev", turns=[dict(speaker="a", text="想看书")], gold=dict(events=[]))]
        for result in (dict(status="NOT_RUN", reason="missing"),
                       dict(status="RUN", performance={"predictor_calls": 2}, outputs=[]),
                       dict(status="RUN", performance={"predictor_calls": True}, outputs=[])):
            with self.subTest(result=result), patch("s90_lanes.eval.run.infer", return_value=result) as call:
                error = "unavailable" if result["status"] == "NOT_RUN" else "unmatched prediction budget"
                with self.assertRaisesRegex((RuntimeError, ValueError), error):
                    panel.measure(rows, "s90-engine")
                call.assert_called_once()

    def test_real_worker_only_receives_turns(self):
        from s90_lanes.eval.dataset import read_rows
        from s90_lanes.eval.run import infer
        rows = read_rows("dev")[:2]
        with patch("s90_lanes.eval.run.infer", wraps=infer) as call:
            result = panel.measure(rows, "s90-engine")
        self.assertEqual(call.call_count, 1)
        self.assertEqual(call.call_args.args[0], [{"turns": row["turns"]} for row in rows])
        self.assertEqual(result["performance"]["predictor_calls"], 2)
        self.assertEqual(result["metrics"]["samples"], 2)
        self.assertEqual(len(result["predictions"]), 12)
        self.assertNotIn("outputs", result)
        self.assertNotIn("gold", result)
        self.assertGreater(result["model_bytes"], 0)

    def test_inconsistent_cpu_bands_fail_before_scoring(self):
        from s90_lanes.eval.dataset import read_rows
        from s90_lanes.eval.run import infer
        rows = read_rows("dev")[:2]
        response = infer([dict(turns=row["turns"]) for row in rows], *panel._spec("s90-engine")[:2])
        response["performance"]["cpu_by_length"].clear()
        with patch("s90_lanes.eval.run.infer", return_value=response), \
                self.assertRaisesRegex(ValueError, "measurement"):
            panel.measure(rows, "s90-engine")

    def test_unknown_arm_fails_before_inference(self):
        with patch("s90_lanes.eval.run.infer") as call, self.assertRaises(ValueError):
            panel.measure([], "unknown")
        call.assert_not_called()

    def test_empty_and_duplicate_panels_are_rejected(self):
        for keys in ([], ["external_b", "external_b"]):
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "distinct arms"):
                panel.run_panel(keys)


class TestVersionEffects(unittest.TestCase):
    def test_each_card_holds_the_other_revisions_fixed(self):
        cards = factorial.version_grid(matrix.PINS, matrix.PROJECT_PINS)
        self.assertEqual(len(cards), 16)
        self.assertEqual(len({tuple(card.values()) for card in cards.values()}), 16)
        self.assertEqual(cards["previous"], matrix.PINS)
        self.assertEqual(cards["ABCD"], matrix.PROJECT_PINS)
        self.assertEqual(cards["new-AC"], dict(matrix.PINS, A=matrix.PROJECT_PINS["A"],
                                               C=matrix.PROJECT_PINS["C"]))
        with self.assertRaises(ValueError):
            factorial.version_grid({}, matrix.PROJECT_PINS)

    def test_three_way_interaction_is_averaged_over_orders_not_subsets(self):
        values = {s: (12 * ("A" in s) + 18 * set("ABC").issubset(s)) / 100
                  for s in factorial.subsets("ABCD")}
        result = factorial.decompose(values)
        self.assertEqual(result["delta"], 0.3)
        self.assertEqual(result["contributions"], dict(A=0.18, B=0.06, C=0.06, D=0))
        self.assertEqual(result["margins"]["A"], dict(min=0.12, max=0.3, first=0.12, last=0.3))
        self.assertEqual(result["margins"]["D"], dict(min=0, max=0, first=0, last=0))

    def test_zero_net_effect_can_hide_opposite_marginals(self):
        values = {"": 3, "B": 1, "C": 4, "BC": 3}
        result = factorial.decompose(values, "BC")
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["contributions"], dict(B=-1.5, C=1.5))
        self.assertEqual(result["margins"]["B"], dict(min=-2, max=-1, first=-2, last=-1))
        self.assertIsNone(factorial.decompose(dict(values, B=None), "BC"))
        for invalid in (True, float("nan"), "0"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                factorial.decompose(dict(values, BC=invalid), "BC")
        for lanes in ("", "CB", "BBC", "ABCD"):
            with self.subTest(lanes=lanes), self.assertRaises(ValueError):
                factorial.decompose(values, lanes)

    def test_unavailable_combinations_never_become_zero_effects(self):
        result = factorial.analyze({}, ["raw", "joint"], projected={"joint"})
        self.assertEqual(len(result["raw"]["missing"]), 16)
        self.assertEqual(len(result["joint"]["missing"]), 8)
        self.assertFalse(result["joint"]["complete"])
        self.assertNotIn("effects", result["raw"])
        self.assertIn("new-A/joint", result["joint"]["missing"])
        self.assertNotIn("previous/joint", result["joint"]["missing"])


class TestMatrix(unittest.TestCase):
    def test_latest_lanes_pin_named_branches_once_and_reject_ambiguous_short_ids(self):
        pins = list(matrix.PROJECT_PINS.values())
        with patch.object(matrix, "_git", side_effect=[Mock(stdout=pin + "\n") for pin in pins]) as git_call:
            card = matrix.latest_lanes(Path("local"))
        self.assertEqual(card, matrix.accepted_lanes("local", matrix.PROJECT_PINS))
        for call, lane in zip(git_call.call_args_list, card.values(), strict=True):
            self.assertEqual(call.args, (lane.repo, "rev-parse", "--verify", "--short=12",
                                         "refs/heads/" + lane.branch))
        with patch.object(matrix, "_git", return_value=Mock(stdout="a" * 13)), self.assertRaises(ValueError):
            matrix.latest_lanes("local")

    def test_native_checks_require_each_module_to_run_without_skips(self):
        cases = [
            (0, "Ran 1 test in 0.01s\n\nOK\n", 1, True),
            (0, "Ran 0 tests in 0.01s\n\nOK\n", 0, False),
            (0, "Ran 3 tests in 0.01s\n\nOK (skipped=1)\n", 3, False),
            (1, "FAIL: test_pool (Module)\nprivate input\nRan 8 tests in 1.01s\nFAILED\n", 8, False),
        ]
        responses = [subprocess.CompletedProcess([], rc, stdout="private input", stderr=text)
                     for rc, text, _, _ in cases]
        with patch.object(subprocess, "run", side_effect=responses) as run:
            checks = matrix.check_modules(Path("trial"))
        self.assertEqual(list(checks), list(matrix.MODULES))
        self.assertNotIn("private input", json.dumps(checks))
        for module, call, (rc, _, count, passed) in zip(matrix.MODULES, run.call_args_list, cases, strict=True):
            self.assertEqual(call.args[0][1:], ["-B", "-m", "unittest", "-q", module])
            self.assertEqual(call.kwargs["cwd"], Path("trial"))
            self.assertNotIn("PYTHONPATH", call.kwargs["env"])
            self.assertEqual(checks[module]["tests"], count)
            self.assertEqual(checks[module]["rc"], rc)
            self.assertIs(checks[module]["passed"], passed)
        self.assertEqual(checks[matrix.MODULES[-1]]["failed_cases"], ["test_pool"])
        broken = subprocess.CompletedProcess([], 0, stderr="OK\n")
        with patch.object(subprocess, "run", return_value=broken):
            self.assertFalse(any(item["passed"] for item in matrix.check_modules(".").values()))

    def test_compatibility_failure_does_not_erase_measured_scores_or_hide_conflicts(self):
        from contextlib import contextmanager

        @contextmanager
        def isolate(repo, head, lanes):
            name = "".join(lane.name for lane in lanes)
            if name == "AC":
                raise MergeConflict("C", ["s90_lanes/predicate/example.py"])
            yield name

        def tests(name):
            failures = ["test_pool"] if "D" in name else []
            return {m: dict(tests=2, rc=int(bool(failures)), passed=not failures, failed_cases=failures)
                    for m in matrix.MODULES}

        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial", isolate), patch.object(matrix, "check_modules", side_effect=tests), \
                patch.object(matrix, "_run", side_effect=lambda tree, keys: self.panel(keys)):
            result = matrix.experiment(".", "123456789abc", matrix.accepted_lanes(), verify=True)
        self.assertFalse(result["checks_passed"])
        self.assertIn("ABCD/s90-engine", result["arms"])
        self.assertNotIn("AC", result["checks"])
        self.assertTrue(result["conflicts"]["AC"]["aborted"])
        self.assertIn("test_pool 在 D、ABCD 未通过", report.markdown(result))
        self.assertIn("AC | 未运行", report.markdown(result))

    def test_chain_replays_both_endpoints_and_checks_proposals_against_c(self):
        with self.assertRaisesRegex(ValueError, "round4"):
            matrix.build_plan(chain=True)
        plan = matrix.build_plan(round4=True, previous=True, chain=True)
        self.assertEqual(plan["BC"], ("CB-bind",))
        self.assertEqual(plan["ABC"], ("CB-bind+A-joint",))
        self.assertEqual(plan["previous"], plan["ABCD"])
        self.assertNotIn("BC", matrix.R4_PLAN)
        panels = {name: self.panel(keys) for name, keys in plan.items()}
        for name in ("previous", "ABCD"):
            for key in ("C-candidates", *panel.CHAIN):
                panels[name]["arms"][key]["pools"]["predicate"] = dict(
                    sets=["fixture"], reachable=[True], sizes=[1])
        data = matrix.summarize(panels, plan)
        pairs = [(d["before"], d["after"]) for d in data["comparisons"]]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertIn(("ABCD/CB-bind", "ABCD/CB-bind+A-joint"), pairs)
        self.assertIn(("ABCD/s90-engine", "ABCD/s90-engine+A-joint"), pairs)
        self.assertIn(("ABCD/B-bind", "ABCD/CB-bind"), pairs)
        self.assertIn(("ABC/CB-bind+A-joint", "ABCD/CB-bind+A-joint"), pairs)
        panels["previous"]["arms"]["CB-bind"]["pools"]["predicate"]["sets"][0] = "changed"
        with self.assertRaisesRegex(ValueError, "chained candidates"):
            matrix.summarize(panels, plan)

    def test_two_public_cards_replay_every_api_and_attribute_projection_to_a(self):
        from contextlib import contextmanager

        @contextmanager
        def isolate(repo, head, lanes):
            yield {lane.name: lane.commit for lane in lanes}

        def run(card, keys):
            result = self.panel(keys)
            if card.get("A") == matrix.ROUND4_PINS["A"]:
                result["arms"]["B-aligned+A-joint"]["predictions"] = "older"
            return result

        current = {k: str(i) * 12 for i, k in enumerate("ABCD", 1)}
        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial", isolate), patch.object(matrix, "_run", side_effect=run):
            result = matrix.experiment(Path("."), "123456789abc", matrix.accepted_lanes(pins=current),
                                       previous=matrix.accepted_lanes(pins=matrix.ROUND4_PINS),
                                       round4=True, all_versions=True)
        pairs = {(p["before"], p["after"]) for p in result["comparisons"]}
        for key in (*panel.R4_PREDICTORS, *panel.PROJECTED):
            self.assertIn(("previous/" + key, "ABCD/" + key), pairs)
            self.assertTrue(result["factorial"][key]["complete"])
            self.assertEqual(result["factorial"][key]["orders"], 24)
        effect = result["factorial"]["B-aligned+A-joint"]
        self.assertEqual(len(effect["projection_changes"]["A"]), 8)
        self.assertEqual(effect["projection_changes"]["B"], [])
        self.assertIn("previous/D-joint88 → ABCD/D-joint88", report.markdown(result))

    def test_original_card_never_receives_a_public_api_it_lacks(self):
        plan = matrix.build_plan(round4=True, previous=True, previous_public=False)
        self.assertEqual(plan["previous"], matrix.PLAN["ABCD"])
        with self.assertRaisesRegex(ValueError, "two public API cards"):
            matrix.build_plan(round4=True, previous=True, previous_public=False, all_versions=True)

    def test_round4_card_adds_public_arms_without_mutating_legacy_plan(self):
        plan = matrix.build_plan(round4=True)
        self.assertIn("B-bind", plan["B"])
        self.assertIn("C-candidates", plan["C"])
        self.assertIn("D-joint88", plan["D"])
        self.assertIn("B-aligned+A-joint", plan["AB"])
        self.assertIn("C-boundary+A-joint", plan["AC"])
        self.assertTrue(set(matrix.R4_PREDICTORS) <= set(plan["ABCD"]))
        self.assertNotIn("B-bind", matrix.PLAN["B"])
        self.assertNotIn("D-joint88", matrix.PLAN["D"])
        self.assertEqual(matrix.ROUND4_PINS["D"], "65104003b0b3")

    def test_lane_cards_reject_incomplete_or_non_hash_pins(self):
        for pins in (
                {},
                dict(matrix.PINS, A="ABCDEF123456"),
                dict(matrix.PINS, B="0123456789AB"),
                dict(matrix.PINS, C=None),
                dict(matrix.PINS, D=123456789012)):
            with self.subTest(pins=pins), self.assertRaisesRegex(ValueError, "pin"):
                matrix.accepted_lanes(pins=pins)

    def test_experiment_rejects_invalid_lane_commit_before_trial(self):
        lanes = matrix.accepted_lanes()
        lanes["B"] = Lane("B", lanes["B"].repo, lanes["B"].branch, "not-a-pin")
        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial") as start, \
                self.assertRaisesRegex(ValueError, "lab-only"):
            matrix.experiment(Path("."), "123456789abc", lanes)
        start.assert_not_called()

    def test_cli_uses_compatible_pins_and_keeps_legacy_invocation(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        with TemporaryDirectory() as folder, patch.object(report, "_git") as git_call, \
                patch.object(report, "experiment") as experiment, patch.object(report, "publish"), \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            git_call.return_value.stdout = "123456789abc"
            experiment.return_value = dict(complete=True, default_intact=True, arms={}, comparisons=[])
            argv = ["report", "--output", str(Path(folder) / "out")]
            for extra, expected in (([], matrix.PINS), (["--project-decoded"], matrix.PROJECT_PINS),
                                    (["--pins", *matrix.PROJECT_PINS.values()], matrix.PROJECT_PINS)):
                with patch("sys.argv", argv + extra):
                    report.main()
                    card = experiment.call_args.args[2]
                    self.assertEqual({k: lane.commit for k, lane in card.items()}, expected)
                    self.assertEqual(experiment.call_args.kwargs["project"], "--project-decoded" in extra)
            with patch("sys.argv", argv + ["--project-decoded", "--pins", *matrix.PINS.values()]), \
                    self.assertRaises(SystemExit) as error:
                report.main()
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(experiment.call_count, 3)

    def test_default_cli_pins_once_or_replays_the_exact_card(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        card = matrix.accepted_lanes(pins=matrix.ROUND4_PINS)
        with TemporaryDirectory() as folder, patch.object(report, "_git", return_value=Mock(stdout="123456789abc")), \
                patch.object(report, "latest_lanes", return_value=card) as latest, \
                patch.object(report, "experiment") as experiment, patch.object(report, "publish") as publish, \
                redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            argv = ["report", "--defaults", "--output", str(Path(folder) / "dev")]
            experiment.return_value = dict(complete=True, default_intact=True, arms={}, comparisons=[],
                                           checks_passed=False)
            with patch("sys.argv", argv + ["--verify"]), self.assertRaises(SystemExit) as rc:
                report.main()
            self.assertEqual(rc.exception.code, 1)
            self.assertIs(experiment.call_args.args[2], card)
            self.assertTrue(experiment.call_args.kwargs["defaults"] and experiment.call_args.kwargs["verify"])
            publish.assert_called_once()
            with patch("sys.argv", argv + ["--pins", *matrix.PROJECT_PINS.values()]):
                report.main()
            self.assertEqual(experiment.call_args.args[2], matrix.accepted_lanes(pins=matrix.PROJECT_PINS))
            for extra in (["--chain"], ["--factorial"], ["--pins", *matrix.PINS.values()]):
                with patch("sys.argv", argv + extra), self.assertRaises(SystemExit) as rc:
                    report.main()
                self.assertEqual(rc.exception.code, 2)
            latest.assert_called_once_with(Path("/workspace"))
            self.assertEqual(experiment.call_count, 2)

    def example(self):
        rows = [dict(id="demo", domain="daily", family="example", turns=[dict(speaker="a", text="学")],
                     gold=dict(events=[dict(predicate=[0, 0, 1], roles={"actor": [0, 0, 1]})]))]
        result = assess(rows, [dict(events=[], triples=[])])
        result.update(weights={"fixture": "123456789abc"}, model_bytes=1,
                      performance=dict(predictor_calls=1, cpu_ms_p50=1.0,
                                       cpu_ms_p95=1.0, peak_rss_bytes=1024))
        return result

    def panel(self, keys):
        return dict(protocol=dict(split="dev", counts=dict(samples=1, turns=1, roles=1, families=1, long=0)),
                    arms={key: self.example() for key in keys})

    def test_ablation_pins_only_a_and_compares_real_endpoints_and_adjacent_revisions(self):
        from contextlib import contextmanager

        seen = []
        pins = ["1" * 12, "2" * 12, "3" * 12]

        @contextmanager
        def isolate(repo, head, lanes):
            seen.append([(lane.name, lane.commit) for lane in lanes])
            yield len(seen)

        def run(index, keys):
            data = self.panel(keys)
            if index == 2:
                data["arms"][panel.FACADE]["predictions"] = "different"
            return data

        with patch.object(matrix, "_git", return_value=Mock(returncode=0, stdout=pins[-1])) as git_call, \
                patch.object(matrix, "trial", isolate), patch.object(matrix, "_run", side_effect=run):
            result = matrix.ablate_a(".", "123456789abc", via=pins[:2])
        self.assertEqual(seen, [[], *[[("A", pin)] for pin in pins]])
        refs = [call.args[-1] for call in git_call.call_args_list if call.args[1] == "rev-parse"]
        self.assertEqual(refs, ["refs/heads/work/r73-auto-dev"])
        self.assertEqual(result["a_sequence"], dict(base=None, A1=pins[0], A2=pins[1], A=pins[2]))
        self.assertTrue(result["complete"] and result["default_intact"])
        self.assertFalse(result["facade_intact"] or result["allow_external_ready"])
        pairs = {(d["before"], d["after"]) for d in result["comparisons"]}
        self.assertEqual(len(result["comparisons"]), 6 * len(matrix.DEFAULT_ROUTES))
        self.assertEqual(len(pairs), len(result["comparisons"]))
        for a, b in (("base", "A"), ("A1", "A2"), ("A2", "A"), ("A1", "A")):
            self.assertIn((a + "/s90-engine", b + "/s90-engine"), pairs)
        self.assertTrue(all(not d["role_effect"]["details"] for d in result["comparisons"]))
        self.assertNotIn("binding_trace", json.dumps(result))
        with TemporaryDirectory() as folder:
            output = Path(folder) / "ablation"
            report.publish(result, output)
            summary = (output / "summary.md").read_text()
            self.assertIn("A 单路消融", summary)
            self.assertIn("与自身基线的评分投影有变化", summary)
            self.assertIn("base/s90-engine → A/s90-engine", summary)
            self.assertIn("没有丢失角色命中或新增角色误报", summary)
            self.assertNotIn("binding_trace", (output / "matrix.json").read_text())

    def test_ablation_cli_does_not_resolve_other_lanes_and_fails_on_facade_drift(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO

        pin = "3" * 12
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch.object(report, "_git", return_value=Mock(stdout="123456789abc")), \
                patch.object(report, "latest_lanes") as latest, patch.object(report, "experiment") as full, \
                patch.object(report, "ablate_a") as ablate, patch.object(report, "publish") as publish:
            argv = ["report", "--output", str(Path(folder) / "out")]
            ablate.return_value = dict(complete=True, default_intact=True, facade_intact=True, arms={},
                                       comparisons=[], checks_passed=True)
            with patch("sys.argv", argv + ["--ablate-a"]):
                report.main()
            self.assertIsNone(ablate.call_args.kwargs["pin"])
            ablate.return_value["facade_intact"] = False
            via = ["1" * 12, "2" * 12]
            with patch("sys.argv", argv + ["--ablate-a", pin, "--via", *via, "--stages", "--verify"]), \
                    self.assertRaises(SystemExit) as rc:
                report.main()
            self.assertEqual(rc.exception.code, 1)
            self.assertEqual(ablate.call_args.kwargs, dict(root=Path("/workspace"), pin=pin, via=via,
                                                         stages=True, verify=True))
            self.assertEqual(publish.call_count, 2)
            for extra in (["--ablate-a", "--defaults"], ["--stages"], ["--via", pin],
                          ["--ablate-a", "--pins", *matrix.PINS.values()]):
                with patch("sys.argv", argv + extra), self.assertRaises(SystemExit) as rc:
                    report.main()
                self.assertEqual(rc.exception.code, 2)
            self.assertEqual(ablate.call_count, 2)
            latest.assert_not_called()
            full.assert_not_called()

    def test_ablation_controls_check_spans_and_weights_but_allow_selection_changes(self):
        plan = {"base": matrix.DEFAULT_ROUTES, "A": (*matrix.DEFAULT_ROUTES, panel.RANKED, panel.BOUNDARIES)}
        panels = {name: self.panel(keys) for name, keys in plan.items()}
        arms = panels["A"]["arms"]
        for key in ("s90-engine", panel.RANKED, panel.BOUNDARIES):
            arms[key]["pools"]["predicate"] = dict(sets=["same"], sizes=[1], reachable=[True])
        arms[panel.BOUNDARIES]["selections"] = ["changed"]
        result = matrix.summarize(panels, plan, ablation=True)
        self.assertEqual(len(result["comparisons"]), 8)
        pairs = {(d["before"], d["after"]) for d in result["comparisons"]}
        self.assertIn(("base/s90-engine", "A/" + panel.RANKED), pairs)
        self.assertIn(("A/" + panel.BOUNDARIES, "A/s90-engine"), pairs)
        with patch.dict(arms[panel.RANKED], model_bytes=100), self.assertRaisesRegex(ValueError, "weights"):
            matrix.summarize(panels, plan, ablation=True)
        arms[panel.BOUNDARIES]["pools"]["predicate"]["sets"][0] = "other"
        with self.assertRaisesRegex(ValueError, "proposal"):
            matrix.summarize(panels, plan, ablation=True)

    def test_ablation_rejects_invalid_unordered_or_duplicate_revisions_before_trials(self):
        prior, pin = "1" * 12, "2" * 12
        with patch.object(matrix, "_lab_only", return_value=True), patch.object(matrix, "trial") as start, \
                patch.object(matrix, "_git", return_value=Mock(returncode=1)):
            for via in ([prior], [pin], ["invalid"], [prior, prior]):
                with self.subTest(via=via), self.assertRaisesRegex(ValueError, "ancestry"):
                    matrix.ablate_a(".", "123456789abc", pin=pin, via=via)
            start.assert_not_called()

    def test_ablation_conflict_does_not_turn_a_missing_endpoint_into_a_zero_effect(self):
        from contextlib import contextmanager

        @contextmanager
        def isolate(repo, head, lanes):
            if lanes:
                raise MergeConflict("A", ["s90_lanes/integration/api.py"])
            yield "base"

        with patch.object(matrix, "_lab_only", return_value=True), patch.object(matrix, "trial", isolate), \
                patch.object(matrix, "_run", side_effect=lambda tree, keys: self.panel(keys)):
            result = matrix.ablate_a(".", "123456789abc", pin="2" * 12, stages=True)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["facade_intact"])
        self.assertEqual(result["comparisons"], [])
        self.assertTrue(result["conflicts"]["A"]["aborted"])
        text = report.markdown(result)
        self.assertIn("合并冲突，已回退，未评分", text)
        self.assertNotIn("终点 A 另跑", text)
        self.assertNotIn("合计", text)

    def test_default_matrix_pairs_all_backgrounds_and_keeps_projection_effects_separate(self):
        from contextlib import contextmanager

        seen = []

        @contextmanager
        def isolate(repo, head, lanes):
            name = "".join(lane.name for lane in lanes) or "base"
            seen.append(name)
            yield name

        def run(name, keys):
            panel_data = self.panel(keys)
            # Simulate a benefit that requires A and B together.
            if "A" in name and "B" in name:
                arm = panel_data["arms"]["s90-engine"]
                arm["metrics"]["role_f1"] = 0.4
                arm["predictions"] = "AB"
            return panel_data

        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial", isolate), patch.object(matrix, "_run", side_effect=run):
            result = matrix.experiment(".", "123456789abc", matrix.accepted_lanes(), defaults=True)
        self.assertEqual(seen, [s or "base" for s in factorial.subsets("ABCD")])
        self.assertTrue(result["complete"] and result["default_intact"])
        pairs = {(d["before"], d["after"]) for d in result["comparisons"]}
        self.assertEqual(len(pairs), len(result["comparisons"]))
        for route in matrix.DEFAULT_ROUTES:
            for group in factorial.subsets("BCD"):
                self.assertIn((f"{group or 'base'}/{route}", f"A{group}/{route}"), pairs)
                self.assertIn((f"base/{route}", f"A{group}/{route}"), pairs)
        self.assertIn(("ABCD/analyze-default", "ABCD/A-joint"), pairs)
        self.assertIn(("A/s90-engine", "A/s90-engine+A-joint"), pairs)
        self.assertIn(("base/local_s89_link87", "D/local_s89_link87"), pairs)
        self.assertEqual(set(result["presence"]), set(matrix.DEFAULT_ROUTES))
        engine = result["presence"]["s90-engine"]
        self.assertEqual(engine["projection_changes"]["A"], ["B", "BC", "BD", "BCD"])
        self.assertEqual(engine["effects"]["role_f1"]["contributions"], dict(A=0.2, B=0.2, C=0, D=0))
        self.assertEqual(engine["effects"]["role_f1"]["margins"]["A"]["first"], 0)
        self.assertEqual(engine["effects"]["role_f1"]["margins"]["A"]["last"], 0.4)
        self.assertNotIn(panel.FACADE, matrix.PLAN["base"])
        with TemporaryDirectory() as scratch:
            output = Path(scratch) / "results"
            report.publish(result, output)
            summary = (output / "summary.md").read_text()
            self.assertIn("| s90-engine | 0.000000 | 0.000000 | 0.400000 | +0.000000 | +0.400000 | +0.400000 |", summary)
            self.assertIn("| s90-engine | +0.200000 | +0.200000 | +0.000000 | +0.000000 | 4/4/0/0 |", summary)
            findings = (output / "findings.md").read_text()
            self.assertIn("| ABCD/s90-engine | 0/0 | 0/0 | +0 | +0 / +0 / +0 / +0 |", findings)
            self.assertIn("去一家族后 F1 Δ", findings)
            self.assertIn("BCD → ABCD", findings)
            self.assertIn("ABCD/s90-engine → ABCD/s90-engine+A-joint", findings)
            self.assertIn("ABCD/analyze-default → ABCD/A-joint", findings)
            self.assertNotIn('"grants"', (output / "matrix.json").read_text())

    def test_default_route_conflict_blocks_attribution_and_mixed_cards_are_rejected(self):
        for flag in ("previous", "all_versions", "round4", "project", "chain"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                matrix.build_plan(defaults=True, **{flag: True})
        plan = matrix.build_plan(defaults=True)
        panels = {name: self.panel(keys) for name, keys in plan.items() if name != "AD"}
        result = matrix.summarize(panels, plan)
        self.assertIsNone(result["default_intact"])
        effects = factorial.analyze(result["arms"], ["s90-engine"], presence=True)
        self.assertEqual(effects["s90-engine"], dict(complete=False, missing=["AD/s90-engine"]))
        self.assertNotIn("AD/s90-engine", {d["after"] for d in result["comparisons"]})
        result.update(plan=plan, base=matrix.BASE, lab="123456789abc", accepted=matrix.ROUND4_PINS,
                      conflicts={"AD": dict(lane="D", paths=["link87/core.py"])}, presence=effects)
        self.assertIn("缺少组合", report.markdown(result))
        self.assertIn("| D → AD | — | — | — | — |", report.default_findings(result))
        with self.assertRaisesRegex(ValueError, "presence"):
            factorial.analyze({}, ["A-joint"], ["A-joint"], presence=True)

    def test_paired_controls_and_all_interactions(self):
        panels = {name: self.panel(keys) for name, keys in matrix.PLAN.items()}
        panels["ABCD"]["arms"]["B-aligned"]["outputs"] = ["private"]
        result = matrix.summarize(panels)
        pairs = {(item["before"], item["after"]): item for item in result["comparisons"]}
        self.assertIn(("base/s90-integrated", "ABCD/s90-integrated"), pairs)
        self.assertIn(("base/s88_original", "D/s88_original"), pairs)
        self.assertIn(("D/local_s89_fit88", "ABCD/local_s89_fit88"), pairs)
        self.assertIn(("B/B-aligned", "ABCD/B-aligned"), pairs)
        self.assertIn(("ABCD/C-boundary", "ABCD/C-boundary+A-history"), pairs)
        self.assertTrue(all(p["same_projection"] for p in pairs.values()))
        self.assertNotIn("outcomes", result["arms"]["ABCD/B-aligned"])
        self.assertNotIn("attribute_outcomes", result["arms"]["ABCD/B-aligned"])
        self.assertNotIn("family_counts", result["arms"]["ABCD/B-aligned"])
        self.assertNotIn("grants", result["arms"]["ABCD/B-aligned"])
        for name in ("pools", "selections", "strict_outcomes"):
            self.assertNotIn(name, result["arms"]["ABCD/B-aligned"])
        self.assertNotIn("outputs", result["arms"]["ABCD/B-aligned"])
        self.assertEqual(len(result["arms"]), sum(map(len, matrix.PLAN.values())))

    def test_protocol_mismatch_and_incomplete_arms_fail_closed(self):
        for error in ("split", "calls", "omitted", "dialogues"):
            panels = {name: self.panel(keys) for name, keys in matrix.PLAN.items()}
            arm = panels["A"]["arms"]["A-joint"]
            if error == "split":
                panels["A"]["protocol"]["split"] = "train"
            elif error == "calls":
                arm["performance"]["predictor_calls"] = 0
            elif error == "omitted":
                del panels["A"]["arms"]["A-joint"]
            else:
                arm["dialogues"] = "changed"
            with self.subTest(error=error), self.assertRaises(ValueError):
                matrix.summarize(panels)

    def test_previous_merge_and_projections_are_paired_without_reusing_scores(self):
        from contextlib import contextmanager

        visited = []

        @contextmanager
        def isolated(repo, head, lanes):
            visited.append(tuple(lane.commit for lane in lanes))
            yield repo

        def measure(tree, keys):
            result = self.panel(keys)
            if visited[-1] == tuple(matrix.PINS.values()):
                result["arms"]["B-aligned"]["predictions"] = "previous"
            return result

        current = dict.fromkeys("ABCD", "123456789abc")
        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial", isolated), patch.object(matrix, "_run", side_effect=measure):
            result = matrix.experiment(Path("."), "123456789abc", matrix.accepted_lanes(pins=current),
                                       project=True, previous=matrix.accepted_lanes())
        self.assertTrue(result["complete"] and result["default_intact"])
        self.assertEqual(result["previous"], matrix.PINS)
        self.assertEqual(visited.count(tuple(matrix.PINS.values())), 1)
        self.assertEqual(visited.count(tuple(current.values())), 1)
        self.assertEqual(result["plan"]["previous"], matrix.PLAN["ABCD"])
        pairs = {(c["before"], c["after"]): c for c in result["comparisons"]}
        self.assertEqual(len(pairs), len(result["comparisons"]))
        self.assertFalse(pairs["previous/B-aligned", "ABCD/B-aligned"]["same_projection"])
        for key in panel.PROJECTED:
            self.assertNotIn(key, matrix.PLAN["ABCD"])
            upstream = key.split("+")[0]
            self.assertIn(("ABCD/" + upstream, "ABCD/" + key), pairs)
            self.assertIn(("ABCD/" + upstream + "+A-history", "ABCD/" + key), pairs)
            self.assertIn(("A" + key[0] + "/" + key, "ABCD/" + key), pairs)
        summary = report.markdown(result)
        self.assertIn("previous/B-aligned → ABCD/B-aligned", summary)
        self.assertIn("来源跨度", summary)
        self.assertIn("17/17", summary)

    def test_projection_weight_drift_and_unplanned_panels_block_comparisons(self):
        plan = matrix.build_plan(project=True, previous=True)
        panels = {name: self.panel(keys) for name, keys in plan.items()}
        with self.assertRaisesRegex(ValueError, "unexpected"):
            matrix.summarize(panels)
        for name, key in (("AB", "B-aligned+A-joint"), ("previous", "B-aligned")):
            arm = panels[name]["arms"][key]
            for invalid in (dict(weights=dict(other="changed")), dict(weights={}), dict(model_bytes=True)):
                with self.subTest(key=key, invalid=invalid), patch.dict(arm, invalid), \
                        self.assertRaisesRegex(ValueError, "weights"):
                    matrix.summarize(panels, plan)
        panels["previous"]["arms"]["s90-integrated"]["predictions"] = "changed"
        self.assertFalse(matrix.summarize(panels, plan)["default_intact"])
        del panels["previous"]
        partial = matrix.summarize(panels, plan)
        self.assertFalse(partial["complete"])
        self.assertIsNone(partial["default_intact"])
        self.assertFalse(any(c["before"].startswith("previous/") for c in partial["comparisons"]))

    def test_full_version_grid_includes_both_endpoints_once_and_tracks_projection_only_changes(self):
        from contextlib import contextmanager

        visited = []

        @contextmanager
        def isolate(repo, head, lanes):
            card = {lane.name: lane.commit for lane in lanes}
            visited.append(card)
            yield card

        def run(card, keys):
            panel_result = self.panel(keys)
            if card.get("B") == matrix.PROJECT_PINS["B"] and "B-aligned" in keys:
                panel_result["arms"]["B-aligned"]["predictions"] = "updated"
            return panel_result

        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial", isolate), patch.object(matrix, "_run", side_effect=run):
            data = matrix.experiment(Path("."), "123456789abc", matrix.accepted_lanes(pins=matrix.PROJECT_PINS),
                                     previous=matrix.accepted_lanes(), project=True, all_versions=True)
        self.assertTrue(data["complete"] and data["default_intact"])
        self.assertEqual(len(visited), 23)
        self.assertEqual(len(data["arms"]), 279)
        self.assertEqual(len(data["comparisons"]), 62)
        self.assertEqual(len(data["versions"]), 16)
        for card in data["versions"].values():
            self.assertEqual(visited.count(card), 1)
            self.assertEqual(list(card), list("ABCD"))
        regular = data["factorial"]["B-aligned"]
        self.assertEqual(regular["orders"], 24)
        self.assertEqual(regular["effects"]["role_f1"]["delta"], 0)
        self.assertEqual(len(regular["projection_changes"]["B"]), 8)
        self.assertEqual(regular["projection_changes"]["C"], [])
        self.assertIsNone(regular["effects"]["source_span_accuracy"])
        joint = data["factorial"]["B-aligned+A-joint"]
        self.assertEqual(joint["fixed_current"], "A")
        self.assertEqual(joint["orders"], 6)
        self.assertNotIn("A", joint["effects"]["role_hit"]["contributions"])
        self.assertNotIn("B-aligned+A-joint", data["plan"]["new-BCD"])
        self.assertIn("B-aligned+A-joint", data["plan"]["new-A"])
        summary = report.markdown(data)
        self.assertIn("0/8/0/0", summary)
        self.assertIn("17/17", summary)
        self.assertNotIn("| new-BCD/", summary)

    def test_conflict_blocks_only_affected_version_effects(self):
        plan = matrix.build_plan(previous=True, project=True, all_versions=True)
        panels = {name: self.panel(keys) for name, keys in plan.items() if name != "new-D"}
        data = matrix.summarize(panels, plan)
        self.assertFalse(data["complete"])
        effects = factorial.analyze(data["arms"], plan["ABCD"], panel.PROJECTED)
        self.assertEqual(effects["B-aligned"]["missing"], ["new-D/B-aligned"])
        self.assertNotIn("effects", effects["B-aligned"])
        self.assertTrue(effects["B-aligned+A-joint"]["complete"])
        self.assertIn("缺少组合", "\n".join(report._factorial_table(effects)))
        with self.assertRaisesRegex(ValueError, "previous pins"):
            matrix.build_plan(all_versions=True)

    def test_intermediate_route_or_default_drift_is_detected(self):
        plan = matrix.build_plan(previous=True, all_versions=True)
        panels = {name: self.panel(keys) for name, keys in plan.items()}
        arm = panels["new-BC"]["arms"]["s90-integrated"]
        arm["predictions"] = "only changed in BC"
        self.assertFalse(matrix.summarize(panels, plan)["default_intact"])
        arm["route"] = "other"
        with self.assertRaisesRegex(ValueError, "predictor or route"):
            matrix.summarize(panels, plan)

    def test_merge_conflict_produces_no_guessed_scores(self):
        from contextlib import contextmanager

        @contextmanager
        def simulate(repo, head, lanes):
            if len(lanes) == 4:
                raise MergeConflict("D", ["link87/core.py"])
            yield repo

        with patch.object(matrix, "_git", return_value=subprocess.CompletedProcess([], 0)), \
                patch.object(matrix, "trial", simulate), patch.object(
                matrix, "_run", side_effect=lambda tree, keys: self.panel(keys)):
            result = matrix.experiment(Path("."), "123456789abc", matrix.accepted_lanes())
        self.assertFalse(result["complete"])
        self.assertEqual(result["conflicts"]["ABCD"]["lane"], "D")
        self.assertFalse(any(k.startswith("ABCD/") for k in result["arms"]))
        self.assertFalse(any(c["after"].startswith("ABCD/") for c in result["comparisons"]))
        self.assertIn("D/s88_original", result["arms"])

    def test_business_changes_block_trial(self):
        with patch.object(matrix, "_git", side_effect=[subprocess.CompletedProcess([], n) for n in (0, 1)]), \
                patch.object(matrix, "trial") as start:
            with self.assertRaisesRegex(ValueError, "lab-only"):
                matrix.experiment(Path("."), "123456789abc", matrix.accepted_lanes())
            start.assert_not_called()

    def test_default_route_regression_is_visible_even_at_equal_f1(self):
        panels = {name: self.panel(keys) for name, keys in matrix.PLAN.items()}
        panels["ABCD"]["arms"]["s90-integrated"]["predictions"] = "different"
        self.assertFalse(matrix.summarize(panels)["default_intact"])


    def test_reports_are_external_atomic_and_non_overwriting(self):
        result = matrix.summarize({name: self.panel(keys) for name, keys in matrix.PLAN.items()})
        result.update(lab="123456789abc", accepted=matrix.PINS, base=matrix.BASE,
                      allow_external_ready=False, conflicts={})
        with TemporaryDirectory() as scratch:
            output = Path(scratch) / "dev"
            report.publish(result, output)
            saved = json.loads((output / "matrix.json").read_text())
            self.assertEqual(saved, result)
            text = (output / "summary.md").read_text()
            self.assertIn("ABCD/C-boundary+A-history", text)
            self.assertIn("0.000000", text)
            self.assertIn("dev", text)
            with self.assertRaises(FileExistsError):
                report.publish(result, output)
            with self.assertRaises(ValueError):
                report.publish(dict(result, invalid=float("nan")), output.parent / "invalid")
            self.assertFalse((output.parent / "invalid").exists())
            (Path(scratch) / ".git").mkdir()
            with self.assertRaises(ValueError):
                report.publish(result, output.parent / "inside")
            self.assertFalse((output.parent / "inside").exists())

    def test_null_measurement_and_blocked_comparison_remain_visible(self):
        result = matrix.summarize({"base": self.panel(matrix.PLAN["base"])})
        result.update(lab="123456789abc", accepted=matrix.PINS, base=matrix.BASE,
                      allow_external_ready=False, conflicts={"ABCD": dict(lane="D", paths=["link87/core.py"])})
        summary = report.markdown(result)
        self.assertIn("link87/core.py", summary)
        self.assertIn("—", summary)
        self.assertNotIn("ABCD/B-aligned", summary)


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", "user.name=LaneE", "-c", "user.email=lane-e@local",
         "-c", "core.autocrlf=false", "-c", "commit.gpgSign=false", *args],
        cwd=root, text=True).strip()


class TestMergeTrial(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "main"
        self.root.mkdir()
        git(self.root, "init", "-q", "-b", "accepted")
        self.path = "s90_lanes/joint/fixture.py"
        self.base = self.commit(self.root, self.path, "base")
        self.source = self.root.parent / "source-lane"
        git(self.root, "clone", "--quiet", "--no-local", str(self.root), str(self.source))
        self.pin = self.commit(self.source, self.path, "accepted")
        self.a = Lane("A", self.source, "accepted", self.pin)

    def commit(self, root, path, value):
        (root / path).parent.mkdir(exist_ok=True, parents=True)
        (root / path).write_text(value + "\n")
        git(root, "add", "--", path)
        git(root, "commit", "-q", "-m", "fixture")
        return git(root, "rev-parse", "--short=12", "HEAD")

    def test_merge_pinned_ancestor_then_dispose(self):
        self.commit(self.source, self.path, "newer")
        (self.root / self.path).write_text("local changes")
        (self.source / self.path).write_text("not committed")
        with trial(self.root, self.base, [self.a]) as tree:
            self.assertEqual((tree / self.path).read_bytes(), b"accepted\n")
            self.assertFalse((tree / ".git/objects/info/alternates").exists())
            self.assertFalse((tree / ".git/MERGE_HEAD").exists())
            self.assertEqual(git(tree, "ls-files", "-u"), "")
        self.assertFalse(tree.exists())
        self.assertEqual((self.root / self.path).read_text(), "local changes")
        self.assertEqual((self.source / self.path).read_text(), "not committed")
        self.assertEqual(git(self.root, "for-each-ref", "refs/lab"), "")

    def test_joint_attribution_dependency_is_available_but_unrelated_files_are_absent(self):
        self.commit(self.root, "event87/judgment.py", "dependency")
        head = self.commit(self.root, "misc/extra.py", "not required")
        with trial(self.root, head, [self.a]) as tree:
            self.assertTrue((tree / "event87/judgment.py").is_file())
            self.assertFalse((tree / "misc/extra.py").exists())

    def test_conflict_aborts_before_error_and_leaves_sources_intact(self):
        other = self.commit(self.root, self.path, "other")
        git_call = isolation._git
        aborted = []

        def observe(tree, *args, **kwargs):
            result = git_call(tree, *args, **kwargs)
            if args == ("merge", "--abort"):
                self.assertFalse((tree / ".git/MERGE_HEAD").exists())
                self.assertEqual(git(tree, "ls-files", "-u"), "")
                self.assertEqual((tree / self.path).read_text(), "other\n")
                aborted.append(tree)
            return result

        with patch.object(isolation, "_git", observe), self.assertRaises(MergeConflict) as error:
            with trial(self.root, other, [self.a]):
                self.fail("a conflicted checkout must never be evaluated")
        self.assertEqual(len(aborted), 1)
        self.assertFalse(aborted[0].exists())
        self.assertEqual(error.exception.lane, "A")
        self.assertEqual(error.exception.paths, [self.path])
        for root, head in [(self.root, other), (self.source, self.pin)]:
            self.assertEqual(git(root, "rev-parse", "--short=12", "HEAD"), head)
            self.assertFalse((root / ".git/MERGE_HEAD").exists())
            self.assertEqual(git(root, "status", "--porcelain"), "")

    def test_only_committed_lane_code_and_reachable_pins(self):
        other = self.commit(self.root, self.path, "not on lane")
        protected = self.commit(self.source, "s90_lanes/eval/api.py", "changed")
        for pin in (other, protected, "HEAD", "--abort"):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                with trial(self.root, self.base, [Lane("A", self.source, "accepted", pin)]):
                    self.fail("unexpected trial")

    def test_cleanup_on_eval_failure_and_reject_duplicate_lane(self):
        with self.assertRaisesRegex(RuntimeError, "predictor"):
            with trial(self.root, self.base, [self.a]) as tree:
                raise RuntimeError("predictor")
        self.assertFalse(tree.exists())
        with self.assertRaises(ValueError):
            with trial(self.root, self.base, [self.a, self.a]):
                self.fail("duplicate lane")

    def test_second_lane_merges_into_first_without_leaking_git_context(self):
        from os import environ
        second = self.root.parent / "other-lane"
        git(self.root, "clone", "-q", "--no-local", str(self.root), str(second))
        path = "link87/second.py"
        pin = self.commit(second, path, "second")
        b = Lane("D", second, "accepted", pin)
        with patch.dict(environ, GIT_DIR=str(self.root / ".git"), GIT_WORK_TREE=str(self.root)):
            with trial(self.root, self.base, [self.a, b]) as tree:
                self.assertEqual((tree / self.path).read_text(), "accepted\n")
                self.assertEqual((tree / path).read_text(), "second\n")
        self.assertFalse((self.root / path).exists())
        self.assertEqual(git(self.root, "status", "--porcelain"), "")

    def test_caller_merge_is_aborted_when_trial_exits_with_active_conflict(self):
        other = self.root.parent / "post-lane-conflict"
        git(self.root, "clone", "-q", "--no-local", str(self.root), str(other))
        (other / self.path).write_text("theirs\n")
        git(other, "add", "--", self.path)
        git(other, "commit", "-q", "-m", "post-yield conflict")
        newer = git(other, "rev-parse", "--short=12", "HEAD")
        with trial(self.root, self.base, []) as tree:
            (tree / self.path).write_text("ours\n")
            git(tree, "add", "--", self.path)
            git(tree, "commit", "-q", "-m", "post-yield local")
            git(tree, "fetch", "-q", str(other),
                f"refs/heads/accepted:refs/lab/post-yield")
            isolation._git(tree, "merge", "--no-commit", newer, check=False)
        self.assertFalse(tree.exists())
        self.assertEqual(git(other, "rev-parse", "--short=12", "HEAD"), newer)
        self.assertFalse((other / ".git/MERGE_HEAD").exists())
        self.assertFalse((self.source / ".git/MERGE_HEAD").exists())


if __name__ == "__main__":
    unittest.main()
