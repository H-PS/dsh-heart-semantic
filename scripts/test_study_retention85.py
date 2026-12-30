from unittest import TestCase
from unittest.mock import patch

from scripts import study_retention85 as study
from scripts import audit_window83 as audit
from s90_lanes.predicate import retention, window
from s90_lanes.predicate.tests.test_window83 import turns


class RetentionControls(TestCase):
    def test_only_uncut_context_can_see_the_expired_question(self):
        dialogue = turns("要一起去吗？", "🍵去", *(["嗯。"] * 49))

        def sees_prompt(rows):
            return any("cross_turn_ellipsis" in row["evidence"] for row in rows if row["span"][0] == 1)

        self.assertTrue(sees_prompt(study.budget_only(dialogue)[0]))
        credit, info = window.predict(dialogue)
        self.assertTrue(sees_prompt(credit))
        with patch.object(window, "_pool", study.isolated_pool):
            isolated, isolated_info = window.predict(dialogue)
        self.assertFalse(sees_prompt(isolated))
        self.assertEqual(isolated_info["replayed"], info["replayed"])
        self.assertEqual(info["replayed"], 1)
        clipped, clipped_info = study.clipped(dialogue)
        self.assertEqual(clipped_info["first_turn"], 1)
        self.assertEqual(clipped_info["replayed"], 0)
        self.assertEqual(clipped, retention.predict(dialogue)[0])

    def test_global_score_may_starve_a_low_scoring_turn(self):
        groups = [[dict(span=[0, start, start + 1], score=float(index > 0), evidence=[])
                   for start in range(8)] for index in range(25)]
        dialogue = turns(*(["甲乙丙丁戊己庚辛"] * 25))
        with patch.object(retention, "_rank_groups", return_value=groups):
            heap, _ = study.global_score(dialogue, order="heap")
            reserve, _ = study.global_score(dialogue, order="reserve")
        self.assertEqual(len(heap), 192)
        self.assertEqual(len(reserve), 192)
        self.assertEqual(heap[0]["span"], [1, 0, 1])
        self.assertEqual(reserve[0]["span"], [0, 0, 1])

    def test_development_geometry_is_exact_deduplicated_and_blind(self):
        rows = [dict(turns=turns("🍵去"), domain="daily", family="d", gold=dict(events=[dict(predicate=[0, 2, 3])])),
                dict(turns=turns("嗯"), domain="qa", family="q", gold=dict(events=[]))]

        def predict(dialogue):
            self.assertEqual(set(dialogue[0]), {"text", "speaker"})
            span = [0, 2, 3] if dialogue[0]["text"] == "🍵去" else [0, 0, 1]
            return [dict(span=span)] * 2, {}

        with patch.object(study, "read_rows", return_value=rows) as reader:
            result = study.development("W", predict)
            reader.assert_called_once_with("dev")
            with self.assertRaisesRegex(RuntimeError, "illegal"):
                study.development("W", lambda dialogue: ([dict(span=[0, 1, 3])], {}))
        self.assertEqual(result["totals"], dict(probes=1, hits=1, candidates=4, unique=2, dialogues=2,
                                                empty=1, empty_with_candidates=1))
        self.assertEqual(result["domains"]["daily"]["hits"], 1)

    def test_supply_distinguishes_missing_and_trimmed_probes(self):
        lines = [audit.line(index, "[甲][乙][丙][丁][戊][己][庚][辛][壬]", "explicit") for index in range(25)]
        groups = [[dict(span=[0, start, start + 1], score=.6, evidence=[])
                   for start in range(8)] for _ in lines]
        spans = [(index, start, start + 1) for index in range(25) for start in range(8 if index < 17 else 7)]
        record = dict(geometry_sha256=audit.digest(spans), quality=dict(feasible_sections=0))
        with patch.object(audit, "corpus", return_value={"dense": lines}), patch.object(audit, "MAIN", (25,)), \
                patch.object(retention, "_rank_groups", return_value=groups):
            result = study.supply({"dense": {25: record}})
            record["geometry_sha256"] = audit.digest([])
            with self.assertRaisesRegex(RuntimeError, "geometry"):
                study.supply({"dense": {25: record}})
        totals = result["totals"]
        self.assertEqual((totals["probes"], totals["missing"], totals["quota_loss"], totals["hits"]),
                         (225, 25, 8, 192))
        self.assertEqual(totals["oracle"], 192)
        self.assertFalse(result["feasible"])

    def test_leave_one_out_keeps_overlapping_windows_together_and_checks_alignment(self):
        records = {"a": {20: dict(quality=dict(hits=3, probes=4)), 50: dict(quality=dict(hits=2, probes=3)),
                         52: dict(drift=dict(lost=4))}, "b": {20: dict(quality=dict(hits=0, probes=1))}}
        baseline = {"a": dict(hits=2, probes=7), "b": dict(hits=1, probes=1)}
        groups = study.family_counts(records)
        self.assertEqual(groups["a"], dict(hits=5, probes=7))
        comparison = study.leave_one_out(groups, baseline)
        self.assertEqual(comparison["hit_delta"], 2)
        self.assertEqual(comparison["without"]["a"]["recall_delta"], -1)
        self.assertEqual(comparison["without"]["b"]["recall_delta"], 3 / 7)
        for broken in (dict(a=baseline["a"]), dict(baseline, a=dict(hits=1, probes=8))):
            with self.assertRaisesRegex(ValueError, "unaligned"):
                study.leave_one_out(groups, broken)
        single = dict(a=dict(hits=0, probes=0))
        self.assertIsNone(study.leave_one_out(single, single)["without"]["a"]["recall_delta"])

    def test_summary_rejects_missing_sections_and_retains_raw_observations(self):
        workers = {arm: dict(arm=arm, dev=dict(sha256="same"), observations={})
                   for arm in study.ARMS}
        with patch.object(audit, "gates", return_value={}):
            with self.assertRaisesRegex(RuntimeError, "incomplete trajectory"):
                study.summarize(workers)
        self.assertTrue(all("observations" in group for group in workers.values()))
        workers["heap"]["dev"]["sha256"] = "different"
        with self.assertRaisesRegex(RuntimeError, "dev split"):
            study.summarize(workers)

    def test_worker_restores_routes_after_an_exception(self):
        with patch.object(audit, "worker", side_effect=RuntimeError("abort")):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                study.measure("context")
        self.assertIs(window.predict, study._credit)
        self.assertIs(window._pool, study._pool)
