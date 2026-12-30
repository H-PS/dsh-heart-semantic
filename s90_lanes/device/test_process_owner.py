"""Leases live in one simulator, even if the host forks or snapshots its data."""
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
import os
import pickle
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .api import Simulator
from .recorded import ReceiptJournal, RecordedSimulator
from .test_device import ALL, PANEL


class OwnerTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.book = ReceiptJournal.create(Path(tmp.name) / "local.db", device=11)

    def ready(self, recorded=False):
        sim = RecordedSimulator(self.book) if recorded else Simulator(11)
        sim.connect(PANEL)
        lease = sim.grant(17, ALL, ttl=5, simulate=True)
        plan = sim.preview(lease, {"power": True})
        before = sim.sample(lease, PANEL, ALL, {"power": False, "level": 1})
        approval = sim.confirm(lease, plan, before, **({"operation": 8} if recorded else {}))
        return sim, lease, approval

    def test_holder_cannot_be_copied_before_transfer(self):
        for recorded in (False, True):
            sim, lease, approval = self.ready(recorded)
            with self.assertRaisesRegex(TypeError, "simulator"):
                copy(sim)
            with self.assertRaisesRegex(TypeError, "simulator"):
                deepcopy((sim, lease, approval))
            with self.assertRaisesRegex(TypeError, "simulator"):
                pickle.dumps(sim)
            successor = sim.transfer(lease, 22)
            self.assertFalse(successor.simulate)
            self.assertEqual(successor.expires, lease.expires)
            with self.assertRaises(ValueError):
                sim.simulate(lease, approval)
            self.assertIsNone(self.book.read(17, 8))

    def test_authority_does_not_travel_with_plain_data(self):
        sim, lease, approval = self.ready(True)
        for ticket, permit in [(replace(lease), approval), (lease, deepcopy(approval))]:
            with self.assertRaises(ValueError):
                sim.simulate(ticket, permit)
        self.assertIsNone(self.book.read(17, 8))
        attempt = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, {"power": True, "level": 1})
        result = sim.verify(lease, attempt, after)
        self.assertEqual(result.status, "complete")
        self.assertIs(sim.verify(lease, attempt, None), result)
        self.assertEqual(copy(self.book).read(17, 8).status, "complete")

    def test_changed_process_rejected_before_reservation(self):
        sim, lease, approval = self.ready(True)
        with patch("os.getpid", return_value=os.getpid() + 1):
            with self.assertRaisesRegex(ValueError, "process"):
                sim.simulate(lease, approval)
        self.assertIsNone(self.book.read(17, 8))
        self.assertEqual(sim.status["phase"], "confirmed")
        self.assertEqual(sim.simulate(lease, approval).number, 1)

    def test_no_other_process_can_advance_clock_or_restart(self):
        for action in ("clock", "forget", "manual", "transfer", "stop", "disconnect",
                       "revoke", "status", "plan", "sample"):
            sim, lease, approval = self.ready()
            perform = {
                "clock": lambda: sim.advance(5),
                "forget": sim.forget,
                "manual": sim.takeover,
                "transfer": lambda: sim.transfer(lease, 22),
                "stop": sim.emergency_stop,
                "disconnect": sim.disconnect,
                "revoke": lambda: sim.revoke(lease),
                "status": lambda: sim.status,
                "plan": lambda: sim.current_plan(lease),
                "sample": lambda: sim.sample(lease, PANEL, ALL, {}),
            }[action]
            with self.subTest(action=action), patch("os.getpid", return_value=os.getpid()+1):
                with self.assertRaisesRegex(ValueError, "process"):
                    perform()
            self.assertEqual(sim.status["phase"], "confirmed")
            self.assertEqual(sim.simulate(lease, approval).number, 1)
        sim = Simulator(11)
        with patch("os.getpid", return_value=os.getpid()+1):
            with self.assertRaisesRegex(ValueError, "process"):
                sim.connect(PANEL)
        sim.connect(PANEL)
        with patch("os.getpid", return_value=os.getpid()+1):
            with self.assertRaisesRegex(ValueError, "process"):
                sim.grant(7, ALL, ttl=2)
        sim.emergency_stop()
        with patch("os.getpid", return_value=os.getpid()+1):
            with self.assertRaisesRegex(ValueError, "process"):
                sim.reset()
        self.assertEqual(sim.status["state"], "stopped")

    def test_inherited_receipts_cannot_be_settled_or_replayed(self):
        sim, lease, approval = self.ready(True)
        attempt = sim.simulate(lease, approval)
        after = sim.sample(lease, PANEL, ALL, {"power": True, "level": 1})
        with patch("os.getpid", return_value=os.getpid()+1):
            with self.assertRaisesRegex(ValueError, "process"):
                sim.verify(lease, attempt, after)
        self.assertFalse(self.book.read(17, 8).settled)
        result = sim.verify(lease, attempt, after)
        with patch("os.getpid", return_value=os.getpid()+1):
            with self.assertRaisesRegex(ValueError, "process"):
                sim.verify(lease, attempt, None)
        self.assertIs(sim.verify(lease, attempt, None), result)
        self.assertTrue(self.book.read(17, 8).settled)

    def test_real_fork_cannot_consume_an_approval_after_parent_stop(self):
        if not hasattr(os, "fork"):
            # No inherited address space on spawn. Verify its serialization boundary.
            with self.assertRaisesRegex(TypeError, "simulator"):
                pickle.dumps(self.ready(True))
            return
        sim, lease, approval = self.ready(True)
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(writer)
                if os.read(reader, 1) != b"s":
                    os._exit(2)
                try:
                    sim.simulate(lease, approval)
                except ValueError as exc:
                    os._exit(0 if "process" in str(exc) else 3)
                os._exit(1)
            finally:
                os._exit(4)
        os.close(reader)
        try:
            sim.emergency_stop()
            os.write(writer, b"s")
        finally:
            os.close(writer)
            code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        self.assertEqual(code, 0)
        self.assertIsNone(self.book.read(17, 8))
        self.assertEqual(sim.status["simulated_attempts"], 0)
        fresh, grant, current = self.ready(True)
        self.assertEqual(fresh.simulate(grant, current).number, 1)
