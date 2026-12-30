"""Check projection evidence against the versioned observations, not only IDs."""
from hashlib import sha256
import json
from unittest import TestCase

from scripts import replay_dream_contrast as replay
from scripts.replay_dream_worker import BINDING, DreamSession, sync


class ContrastReplayTests(TestCase):
    def setUp(self):
        self.rows = replay.calibration()[0]
        self.parent = sync(DreamSession(**BINDING), self.rows)
        self.items = self.parent["candidates"]

    def test_parent_cannot_be_relabelled_when_a_time_witness_exists(self):
        replay.validate(self.rows, self.parent, self.parent, "parent")
        with self.assertRaisesRegex(ValueError, "wrong recombination"):
            replay.validate(self.rows, self.parent, self.parent, "contrast")

    def test_observed_field_without_the_versioned_source_is_not_a_witness(self):
        cases = replay.calibration()
        rows = cases[1]
        parent = sync(DreamSession(**BINDING), rows)
        changed = json.loads(replay.encode(parent))
        changed["candidates"][3]["subject"] = "乙"
        with self.assertRaises(ValueError):
            replay.validate(rows, parent, changed, "contrast")

    def test_invalid_grant_or_reality_write_cannot_score(self):
        for key, value in (("memory_eligible", 0), ("persistent", True)):
            bad = json.loads(replay.encode(self.parent))
            bad[key] = value
            with self.assertRaises(ValueError):
                replay.validate(self.rows, self.parent, bad, "parent")
        bad = json.loads(replay.encode(self.parent))
        bad["reality"]["write_count"] = 1
        with self.assertRaises(ValueError):
            replay.validate(self.rows, self.parent, bad, "parent")

    def test_missing_or_reordered_candidates_do_not_score(self):
        for values in (self.items[:3], self.items[::-1], self.items + self.items[:1]):
            with self.assertRaises(ValueError):
                replay.validate(self.rows, self.parent, dict(self.parent, candidates=values), "parent")

    def test_calibration_all_policies_and_reverse(self):
        rows, samples = replay.panel(smoke=True)
        self.assertEqual(replay.panel(smoke=True, reverse=True)[0], rows)
        self.assertEqual(set(samples), set(replay.ARMS))
        self.assertTrue(all(len(t) == 4 for t in samples.values()))
        totals = replay.summary(rows)["smoke"]
        self.assertEqual(totals["avoidable"], dict(parent=2, time_only=1, subject_only=1, contrast=0))
        self.assertEqual(totals["unavoidable"], 1)
        self.assertEqual(totals["separated"], 1)

    def test_timings_must_cover_every_arm_and_case_with_no_boolean(self):
        samples = {name: [10, 2, 3, 5] for name in replay.ARMS}
        self.assertEqual(replay.costs(samples, 4)["parent"], [3, 10, 10])
        for bad in ([], [True, 2, 3, 4], [0, 2, 3, 4], [1.0, 2, 3, 4]):
            with self.assertRaises(ValueError):
                replay.costs(dict(samples, parent=bad), 4)
        with self.assertRaises(ValueError):
            replay.costs(dict(samples, extra=[1]*4), 4)

    def test_recount_requires_original_parent_inputs_in_order_for_every_seed(self):
        rows, _ = replay.panel(smoke=True)
        historical = [dict(r, group="r54") for r in rows]
        runs = [dict(seed=seed, evidence=dict(rows=[
            dict(input_sha256=r["input_sha256"], packets=dict(background=r["parent_sha256"]))
            for r in rows])) for seed in replay.SEEDS]
        replay.check_parent(historical, runs)
        runs[-1]["evidence"]["rows"].reverse()
        with self.assertRaisesRegex(ValueError, "parent drift"):
            replay.check_parent(historical, runs)

    def test_cold_time_measurements_and_predictions_are_bound_to_order(self):
        rows, samples = replay.panel(smoke=True)
        run = dict(cold_ns=1, wall_ns=2 + sum(sum(s) for s in samples.values()),
                   peak_kib=10, seed=11, cpu_ns=samples, prediction_sha256=replay.digest(rows))
        self.assertEqual(replay.verify_run(run, rows, 11)["costs"], replay.costs(samples, 4))
        for edit in (dict(cold_ns=run["wall_ns"]), dict(seed=23), dict(peak_kib=True),
                     dict(prediction_sha256=replay.digest(rows[::-1])), dict(extra=0)):
            with self.assertRaises(ValueError):
                replay.verify_run(dict(run, **edit), rows, 11)

    def test_valid_id_cannot_cover_a_boolean_source_version_or_an_extra_field(self):
        for field in ("version", "extra"):
            bad = json.loads(replay.encode(self.parent))
            item = bad["candidates"][3]
            if field == "version":
                item["sources"][1][1] = True
                payload = {key: item[key] for key in ("kind", "sources", "supports", "actor",
                           "subject", "predicate", "at_utc", "polarity")}
                raw = replay.encode([BINDING["scope"], payload]).rstrip()
                item["id"] = "dream:" + sha256(raw).hexdigest()[:32]
            else:
                item["extra"] = "unrelated"
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay.validate(self.rows, self.parent, bad, "parent")

    def test_all_arms_missing_a_supported_change_is_not_an_unavoidable_tie(self):
        rows, _ = replay.panel(smoke=True)
        first = rows[0]
        first["choices"] = dict.fromkeys(replay.ARMS, first["choices"]["parent"])
        first["contrast_sha256"] = first["parent_sha256"]
        with self.assertRaisesRegex(ValueError, "available contrast lost"):
            replay.summary(rows)

    def test_missing_branch_cannot_be_hidden_by_unchanged_pair_counts(self):
        rows, _ = replay.panel(smoke=True)
        bad = rows[:1]
        bad[0]["branches"] -= 1
        with self.assertRaisesRegex(ValueError, "coverage drift"):
            replay.summary(bad)
