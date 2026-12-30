"""Recovery and evidence controls for simulated steps, not real devices."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import replay_device_wal as wal


class WalControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = wal.run(11, smoke=True)

    def test_live_snapshot_blocks_reclamation_not_recovery(self):
        wal.validate_run(self.run_data, 11, smoke=True)
        phases = self.run_data["phases"]
        probes = phases["first"]["windows"][0]["checkpoints"]
        self.assertEqual(probes["idle"]["result"], [0, 0, 0])
        self.assertEqual(probes["idle"]["after"], 0)
        self.assertEqual(probes["snapshot"]["result"][0], 1)
        self.assertGreater(probes["snapshot"]["after"], 0)
        for arm in ("delete", "idle", "snapshot"):
            self.assertEqual(phases["retry"]["arms"][arm]["counts"], dict(
                attempts=0, duplicate_attempts=0, settled=3, unresolved=1, missing=0))
            self.assertEqual(phases["fresh"]["arms"][arm]["counts"]["attempts"], 4)

    def test_reject_drift_in_checkpoint_lifetime_or_evidence(self):
        for path, value in (
            (("first", "windows", 0, "checkpoints", "snapshot", "result", 0), 0),
            (("first", "windows", 0, "checkpoints", "idle", "after"), 1),
            (("first", "windows", 1, "checkpoints", "snapshot", "before"), 0),
            (("first", "windows", 0, "arms", "idle", "samples", 0, 1), -1),
            (("first", "exitcode"), 0),
            (("retry", "recovered", "snapshot", "before"), 1),
            (("retry", "recovered", "idle", "after"), 1),
            (("retry", "arms", "snapshot", "counts", "settled"), 4),
            (("fresh", "arms", "delete", "outcomes_sha256"), "wrong"),
        ):
            with self.subTest(path=path):
                bad = deepcopy(self.run_data)
                target = bad["phases"]
                for field in path[:-1]:
                    target = target[field]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    wal.validate_run(bad, 11, smoke=True)

    def test_same_generation_is_not_a_freshness_proof(self):
        with TemporaryDirectory() as tmp:
            observed = wal.rollback(Path(tmp))
        self.assertEqual(observed["current"], [0, None, True, "complete", 1, None])
        self.assertEqual(observed["reserved"], [0, None, False, "unknown", None, None])
        self.assertEqual(observed["empty"], [1, "complete", None, None, None, 1])

    def test_checkpoint_bytes_and_frames_are_linked(self):
        for field in ("before", "frames"):
            bad = deepcopy(self.run_data)
            probes = bad["phases"]["first"]["windows"][0]["checkpoints"]
            if field == "before":
                probes["idle"]["before"] += 1
                probes["snapshot"]["before"] += 1
                probes["snapshot"]["after"] += 1
            else:
                probes["snapshot"]["result"][1] += 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                wal.validate_run(bad, 11, smoke=True)

    def test_two_recovering_writers_cannot_reissue_the_interrupted_step(self):
        with TemporaryDirectory() as tmp:
            rows = wal.interruptions(Path(tmp))
        for arm in ("idle", "snapshot"):
            self.assertEqual([cut["exitcode"] for cut in rows[arm]], [71, 72, 73, 74])
            for index, cut in enumerate(rows[arm]):
                self.assertGreater(cut["wal_bytes"], 0)
                self.assertEqual(cut["contenders"], [0, 0])
                self.assertEqual(cut["retry"][2:5], [True, "complete", 1] if index == 3
                                 else [False, "unknown", None])

    def test_archive_cannot_lose_negative_control_or_change_scope(self):
        context = {"rollback": {"empty": [1]}, "interruptions": {"idle": [0, 0]}}
        files = wal.sources()
        doc = dict(wal.SCOPE, source_commit="b" * 40, sources=files, controls=context,
                   runs=[self.run_data])
        wal.verify(doc, files, context, smoke=True)
        for key, value in (("source_commit", ""), ("sources", {}), ("simulation_only", 1),
                           ("controls", {"interruptions": {"idle": [0, 0]}}), ("runs", [])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                wal.verify(dict(doc, **{key: value}), files, context, smoke=True)
        with self.assertRaises(ValueError):
            wal.verify(doc, files, context, smoke=False)

    def test_recycled_time_series_rejected_even_with_recomputed_costs(self):
        bad = deepcopy(self.run_data)
        arms = bad["phases"]["first"]["windows"][0]["arms"]
        for field in ("samples", "costs"):
            arms["snapshot"][field] = arms["idle"][field]
        with self.assertRaises(ValueError):
            wal.validate_run(bad, 11, smoke=True)
