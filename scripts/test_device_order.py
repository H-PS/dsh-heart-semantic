"""Recovery point and ownership controls for the paired simulation journals."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import replay_device_order as replay


class OrderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = replay.run(11, smoke=True)

    def test_independent_write_and_read_effects(self):
        replay.validate(self.record, 11, smoke=True)
        groups = self.record["restore"]
        for arm in ("held", "write", "read", "ordered"):
            with self.subTest(arm=arm):
                writes = 4 if arm in ("held", "read") else 0
                aliases = 4 if arm in ("held", "write") else 0
                same = groups[arm]["host_same"]["counts"]
                other = groups[arm]["host_other"]["counts"]
                conflict = groups[arm]["displaced"]["counts"]
                self.assertEqual(same["new_claims"], writes)
                self.assertEqual(same["settled"], 3 if writes else 0)
                self.assertEqual(same["pending"], 1 if writes else 0)
                self.assertEqual(other["new_claims"], writes)
                self.assertEqual(other["foreign_visible"], 4 if arm == "held" else 0)
                self.assertEqual(conflict["foreign_visible"], aliases)
                self.assertEqual(conflict["inconsistent"], 4)
                self.assertEqual(conflict["new_claims"], 0)
                self.assertEqual(conflict["attempts"], 0)

    def test_local_snapshots_and_joint_loss(self):
        for arm in ("held", "ordered"):
            data = self.record["restore"][arm]
            for name in ("local_empty", "local_pending"):
                self.assertEqual(data[name]["counts"]["attempts"], 0)
                self.assertEqual(data[name]["counts"]["pending"], 4)
            self.assertEqual(data["both_empty"]["counts"]["attempts"], 4)
            self.assertEqual(data["both_empty"]["counts"]["new_claims"], 4)
            self.assertEqual(self.record["fresh"][arm]["counts"]["attempts"], 4)

    def test_reject_omitted_controls_and_cross_family_misattribution(self):
        for edit in (
            lambda r: r["restore"]["ordered"].pop("both_empty"),
            lambda r: r["restore"].pop("write"),
            lambda r: r["restore"]["held"]["host_same"]["by_family"]["cut"].update(settled=1),
            lambda r: r["restore"]["ordered"]["host_other"]["counts"].update(new_claims=False),
            lambda r: r["restore"]["read"]["displaced"].update(outcomes_sha256="a"*64),
            lambda r: r["first"].update(ordered=r["first"]["held"]),
            lambda r: r.update(steps_per_s=r["steps_per_s"] * 2),
        ):
            record = deepcopy(self.record)
            edit(record)
            with self.assertRaises(ValueError):
                replay.validate(record, 11, smoke=True)

    def test_missing_local_is_not_the_pending_checkpoint(self):
        with TemporaryDirectory() as tmp:
            book = replay.create(Path(tmp), "book")
            panel = replay.base.cases(True)
            local, host = replay.snapshots(book, panel, "fork")
            replay.base.measure("first", 11, {"ordered": book}, panel)
            for point, name, replacement in (("pending", "local_pending", "empty"),
                                             ("final", "host_other", "pending")):
                with self.subTest(point=point):
                    paths = {**local, point: local[replacement]}, host
                    with self.assertRaisesRegex(ValueError, "wrong local snapshot"):
                        replay.replay("ordered", name, book, paths, panel)

    def test_archive_pins_and_mode(self):
        context = dict(exitcode=77)
        files = replay.sources()
        doc = dict(replay.SCOPE, source_commit="a"*40, sources=files, controls=context, runs=[self.record])
        replay.verify(doc, files, context, smoke=True)
        for key, value in (("sources", {}), ("controls", {}), ("source_commit", "bad"),
                           ("simulation_only", 1), ("real_device", "passed"), ("arms", ["ordered"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.verify(dict(doc, **{key: value}), files, context, smoke=True)
        with self.assertRaises(ValueError):
            replay.verify(doc, files, context, smoke=False)


class InterruptedTests(unittest.TestCase):
    def test_crash_rolls_back_local_only(self):
        with TemporaryDirectory() as tmp:
            context = replay.interruptions(Path(tmp))
        self.assertEqual(context["new"], [0, 1])
        self.assertEqual(context["after_cut"], [0, 0])
        self.assertEqual(context["after_restore"], [0, 0])
        self.assertIsNone(context["local_after_cut"])
        self.assertEqual(context["retry_after_cut"], [0, None, False, "unknown", None, None])
        self.assertEqual(context["exitcode"], 77)
