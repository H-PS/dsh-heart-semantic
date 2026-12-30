"""Adversarial checks on the restart panel and its recorded comparisons."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts import replay_personality_epoch as study


class EpochPanel(TestCase):
    def test_control_counts_are_observed_in_both_clock_directions(self):
        rows = study.deadline_controls()
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["legacy"], [False, True])
            self.assertEqual(row["same"], [False, True])
            self.assertEqual(row["changed"], [False, False])
            self.assertEqual(row["erased"], [False, False])
        self.assertEqual({(r["deadline"], r["withdrawn"]) for r in rows},
                         {(d, w) for d in (0, 30, 50, 1e15) for w in (False, True)})

    def test_unrelated_failures_are_never_a_denial(self):
        with self.assertRaises(RuntimeError):
            study.accepted(lambda: (_ for _ in ()).throw(RuntimeError("missing clock")))

    def test_three_case_panel_and_ordinal_pins(self):
        with TemporaryDirectory() as tmp:
            ctrl, pins = study.prepare(Path(tmp), True)
            self.assertEqual(ctrl["prefixes"], 56)
            self.assertEqual(len(pins), 56)
            self.assertEqual(ctrl["turns"], 48)
            pins[0], pins[1] = pins[1], pins[0]
            with self.assertRaisesRegex(ValueError, "pin"):
                study.worker(Path(tmp), True, pins, 11)

    def test_inputs_include_measured_journals_and_model_assets(self):
        hashes = study.sources()
        for name in ("s90_lanes/personality_epoch.py", "s90_lanes/integration/focus_checkpoint.py",
                     "s90_lanes/integration/report_journal.py", "s90_lanes/argument/weights.json",
                     "baselines/s89_b/lexicon.txt", "scripts/replay_personality_epoch.py",
                     "scripts/test_replay_personality_epoch.py"):
            self.assertIn(name, hashes)
        self.assertFalse(any(k.startswith("source/") for k in hashes))


class EpochEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            cls.control, cls.pins = study.prepare(directory, True)
            cls.doc = study.measure(directory, True, cls.control, cls.pins)
        study.verify(cls.doc, True, cls.control, cls.pins)

    def test_paired_packets_deadlines_and_clock_boundaries_are_independently_bound(self):
        for alter in (lambda e: e.update(head_changes_rejected=55),
                      lambda e: e.update(old_low_accepted=0),
                      lambda e: e.update(rollback_rejected=56),
                      lambda e: e["arms"]["higher"].update(stale=52),
                      lambda e: e["arms"]["lower"].update(continuation_sha256="0"*64),
                      lambda e: e["arms"]["legacy"].update(matches=53.0),
                      lambda e: e["deadlines"].pop(),
                      lambda e: e["deadlines"][0].update(erased=[False, True]),
                      lambda e: e["deadlines"][1].update(changed=[0, 0])):
            doc = deepcopy(self.doc)
            alter(doc["runs"][0]["evidence"])
            with self.assertRaises(ValueError):
                study.verify(doc, True, self.control, self.pins)

    def test_wrong_scope_inputs_and_copied_costs_rejected(self):
        for alter in (lambda d: d.update(host="PASS"),
                      lambda d: d.update(generation_calls=False),
                      lambda d: d["controls"].update(turns=49),
                      lambda d: d["sources"].clear(),
                      lambda d: d["runs"].append(d["runs"][0]),
                      lambda d: d["runs"][0].update(seed=23),
                      lambda d: d["runs"][0].update(elapsed_ms=0),
                      lambda d: d["runs"][0].update(order_sha256="0"*64),
                      lambda d: d["runs"][0]["costs"]["lower"].update(samples=True),
                      lambda d: d["runs"][0]["costs"]["higher"].update(wall_p95_ms=0),
                      lambda d: d["runs"][0]["costs"].update(lower=d["runs"][0]["costs"]["legacy"])):
            doc = deepcopy(self.doc)
            alter(doc)
            with self.assertRaises(ValueError):
                study.verify(doc, True, self.control, self.pins)
        with self.assertRaises(ValueError):
            study.verify(self.doc, False, self.control, self.pins)


class IndependentQuotes(TestCase):
    def test_quoted_continuations_match_all_six_original_closures(self):
        records = study.quote_controls()
        self.assertEqual(len(records), 6)
        self.assertEqual(len({r["opening"] for r in records}), 6)
        for record in records:
            self.assertEqual(record["lower"], record["continuous"])
            self.assertEqual(record["higher"], record["continuous"])
            self.assertEqual(record["closures"], [1])


class EpochPairs(TestCase):
    def test_control_and_candidate_replay_the_same_canonical_gate(self):
        # The direct parent always serializes at each comparison.
        snapshot = ([{"flag": True}], [], [])
        before = study._encode(snapshot)
        with self.assertRaises(ValueError):
            study.parent_gate(([{"flag": float("nan")}], [], []), snapshot, before)
        self.assertFalse(study.parent_gate(([{"flag": 1}], [], []), snapshot, before))
        self.assertTrue(study.parent_gate(snapshot, snapshot, before))
        self.assertEqual(study.PAIRED_CLOCKS, dict(legacy=32, lower=4, higher=32,
                                                   json_lower=4, json_higher=32))
        self.assertIn("reports/s90-final/v3/PERSON-EPOCH-r47.json", study.sources(paired=True))

    def test_order_and_costs_are_recomputed_from_each_raw_sample(self):
        order = [2, 1, 0]
        samples = {name: [[i, 110 + j + i, 100 + j + i] for i in order]
                   for j, name in enumerate(study.PAIRED_CLOCKS)}
        costs = {k: study.distribution([(w, c) for _, w, c in xs]) for k, xs in samples.items()}
        study.verify_samples(samples, costs, order, elapsed_ms=1.0)
        for edit in (lambda d: d["legacy"].reverse(),
                     lambda d: d["lower"].pop(),
                     lambda d: d["json_lower"][1].__setitem__(0, True),
                     lambda d: d["json_higher"][0].__setitem__(2, False),
                     lambda d: d["higher"][0].__setitem__(1, 1.0),
                     lambda d: d["higher"][0].__setitem__(1, 200),
                     lambda d: d["legacy"][2].__setitem__(2, -1),
                     lambda d: d.pop("higher")):
            changed = deepcopy(samples)
            edit(changed)
            with self.assertRaises(ValueError):
                study.verify_samples(changed, costs, order, elapsed_ms=1.0)
        with self.assertRaises(ValueError):
            study.verify_samples(samples, dict(costs, lower=costs["legacy"]), order, elapsed_ms=1.0)

    def test_outlier_beyond_p99_cannot_exceed_worker_lifetime(self):
        # One outlier lies beyond p99. The wall time across all arms still has
        # to fit inside the single sequential worker that measured them.
        order = list(range(100))
        samples = {name: [[i, 100 + j, 200 + j] for i in order]
                   for j, name in enumerate(study.PAIRED_CLOCKS)}
        samples["higher"][-1][1] = 999_999
        costs = {k: study.distribution([(w, c) for _, w, c in xs]) for k, xs in samples.items()}
        with self.assertRaisesRegex(ValueError, "worker lifetime"):
            study.verify_samples(samples, costs, order, elapsed_ms=1.0)
