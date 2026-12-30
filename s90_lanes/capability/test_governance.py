"""One trusted, explicitly governed simulation runtime. No real plugin calls."""
from copy import copy, deepcopy
from dataclasses import replace
from threading import Barrier, Thread
from unittest import TestCase
from unittest.mock import patch

from . import api
from .governance import GovernedRuntime
from .runtime import Principal, Target
from .test_contract import LOCAL, REMOTE, UPGRADE, WRITER


class Governance(TestCase):
    def setUp(self):
        self.manager = api.CapabilityManager((LOCAL, REMOTE, UPGRADE, WRITER))
        self.read, = self.manager.install("local", LOCAL)
        self.write, = self.manager.install("writer", WRITER)
        self.peer, = self.manager.install("remote", REMOTE)
        self.rt = GovernedRuntime(self.manager)
        self.owner = Principal("first", "room")
        self.target = Target("room", "draft", 1)
        self.rt.publish(self.target)
        self.chain = (self.read, self.write)
        self.fields = {self.read: {"topic": "fictional"}, self.write: {"brief": True}}

    def release(self, handle, revision=1, limit=1):
        self.rt.configure(handle, revision=revision, audience=(self.owner,), limit=limit)

    def ready(self, op="first"):
        grant = self.rt.grant(self.owner, self.target, self.chain)
        ticket = self.rt.preview(self.owner, grant, op, ("card",), self.fields)
        return self.rt.confirm(self.owner, ticket, self.fields)

    def invoke(self, approval):
        return self.rt.simulate(self.owner, approval, self.fields)

    def test_tail_budget_blocks_whole_plan_before_first_call(self):
        self.release(self.read, limit=2)
        self.release(self.write)
        first, second = self.ready(), self.ready("second")
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            result = self.invoke(first)
            self.assertIs(self.invoke(first), result)
            with self.assertRaisesRegex(ValueError, "budget"):
                self.invoke(second)
            self.assertEqual(sink.call_count, 2)
        self.assertEqual([self.rt.status(h).reserved for h in self.chain], [1, 1])
        self.assertTrue(self.rt.status(self.write).enabled)
        self.assertEqual(self.rt.status(self.write).available, 0)
        self.assertEqual(self.rt.status(self.read).available, 1)
        self.assertEqual(self.rt.inspect(self.owner, second.ticket).attempted, 0)
        self.assertEqual(self.rt.cancel(self.owner, second.ticket).status, "cancelled")

    def test_disabled_then_restored_cannot_reactivate_a_confirmation(self):
        for h in self.chain:
            self.release(h)
        old = self.ready()
        self.rt.configure(self.write, revision=2, audience=(), limit=1)
        stopped = self.rt.status(self.write)
        self.assertTrue(stopped.current)
        self.assertFalse(stopped.enabled)
        self.assertEqual(stopped.available, 0)
        with self.assertRaisesRegex(ValueError, "rollout"):
            self.ready("paused")
        self.release(self.write, 3)
        with self.assertRaisesRegex(ValueError, "policy"):
            self.invoke(old)
        self.assertFalse(self.rt.inspect_state(self.owner, old.ticket).active_grant)
        current = self.ready("new")
        self.assertEqual(self.invoke(current).attempted, 2)
        self.assertEqual([s.revision for s in self.rt.policy_for(self.owner, old.ticket)], [1, 1])
        self.assertEqual([s.revision for s in self.rt.policy_for(self.owner, current.ticket)], [1, 3])

    def test_grant_is_scoped_by_current_handle_and_full_principal(self):
        self.release(self.read)
        with self.assertRaisesRegex(ValueError, "rollout"):
            self.ready()
        self.release(self.write)
        for other in (Principal("second", "room"), Principal("first", "other")):
            target = replace(self.target, space=other.space)
            self.rt.publish(target)
            with self.assertRaisesRegex(ValueError, "rollout"):
                self.rt.grant(other, target, self.chain)
        old = self.ready()
        with self.assertRaises(ValueError):
            self.rt.policy_for(Principal("second", "room"), old.ticket)
        self.assertEqual(self.rt.status(self.read).audience_size, 1)
        self.assertNotIn("fictional", repr(self.rt.policy_for(self.owner, old.ticket)))
        self.assertNotIn("first", repr(self.rt.status(self.read)))

    def test_install_upgrade_and_reinstall_do_not_restore_allowance(self):
        self.release(self.read)
        self.release(self.write, limit=3)
        for index in range(3):
            approval = self.ready(f"op_{index}")
            if index == 0:
                outcome = self.invoke(approval)
            else:
                with self.assertRaisesRegex(ValueError, "budget"):
                    self.invoke(approval)
            if index < 2:
                previous = self.read
                if index == 1:
                    self.manager.uninstall(previous)
                self.read, = self.manager.install("local", UPGRADE)
                self.assertFalse(self.rt.status(previous).current)
                self.assertFalse(self.rt.status(previous).enabled)
                self.chain = (self.read, self.write)
                self.fields[self.read] = self.fields.pop(previous)
                with self.assertRaisesRegex(ValueError, "rollout"):
                    self.ready("unconfigured")
                with self.assertRaisesRegex(ValueError, "revision"):
                    self.release(self.read, revision=index + 1)
                self.release(self.read, revision=index + 2)
                self.assertEqual(self.rt.status(self.read).reserved, 1)
        self.assertEqual(self.rt.inspect(self.owner, outcome.ticket), outcome)
        old, _ = self.rt.policy_for(self.owner, outcome.ticket)
        self.assertEqual((old.provider, old.capability, old.version, old.revision),
                         ("local", "read", 1, 1))
        self.assertEqual(self.rt.status(self.read).policy.version, 2)

    def test_unknown_reserves_suffix_and_retry_does_not_charge_again(self):
        for h in self.chain:
            self.release(h, limit=2)
        first = self.ready()
        second = self.ready("second")
        with patch.object(api, "_mock_call", side_effect=OSError) as sink:
            unknown = self.invoke(first)
            self.assertEqual((unknown.status, unknown.attempted, unknown.completed),
                             ("unknown", 1, ()))
            self.assertIs(self.invoke(first), unknown)
            with self.assertRaisesRegex(ValueError, "unresolved"):
                self.invoke(second)
            self.assertEqual(sink.call_count, 1)
        self.assertEqual([self.rt.status(h).reserved for h in self.chain], [1, 1])

    def test_unselected_candidate_does_not_consume_its_budget(self):
        self.release(self.read)
        self.release(self.write, limit=0)
        grant = self.rt.grant(self.owner, self.target, self.chain)
        ticket = self.rt.preview(self.owner, grant, "task", ("local_note",), self.fields)
        selected = {self.read: self.fields[self.read]}
        approved = self.rt.confirm(self.owner, ticket, selected)
        self.assertEqual(self.rt.simulate(self.owner, approved, selected).attempted, 1)
        self.assertEqual([self.rt.status(h).reserved for h in self.chain], [1, 0])
        self.assertEqual(self.rt.policy_for(self.owner, ticket), (self.rt.status(self.read).policy,))

    def test_concurrent_confirmations_share_the_last_admission(self):
        for h in self.chain:
            self.release(h)
        approvals = [self.ready(op) for op in ("first", "second")]
        gate = Barrier(2, timeout=5)
        outcomes = []

        def compete(approval):
            gate.wait()
            try:
                outcomes.append(self.invoke(approval).status)
            except ValueError as exc:
                outcomes.append(str(exc))

        threads = [Thread(target=compete, args=(approval,)) for approval in approvals]
        with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
                self.assertFalse(thread.is_alive())
            self.assertCountEqual(outcomes, ["simulated_only", "plan exceeds budget"])
            self.assertEqual(sink.call_count, 2)
        self.assertEqual([self.rt.status(h).reserved for h in self.chain], [1, 1])

    def test_peer_change_does_not_revoke_disjoint_grants(self):
        for h in (*self.chain, self.peer):
            self.release(h)
        active = self.ready()
        self.rt.configure(self.peer, revision=2, audience=(), limit=0)
        self.assertTrue(self.rt.inspect_state(self.owner, active.ticket).active_grant)
        self.assertEqual(self.invoke(active).attempted, 2)
        self.assertEqual(self.rt.status(self.peer).reserved, 0)

    def test_bad_policy_and_stale_replacement_are_atomic(self):
        self.release(self.read)
        self.release(self.write)
        old = self.ready()
        before = self.rt.status(self.read)
        valid = dict(revision=2, audience=(self.owner,), limit=3)
        for malformed in (dict(revision=True), dict(revision=1), dict(limit=False),
                          dict(limit=-1), dict(audience=[self.owner]), dict(audience=(None,)),
                          dict(audience=(self.owner, self.owner))):
            with self.subTest(fields=list(malformed)), self.assertRaises(ValueError):
                self.rt.configure(self.read, **(valid | malformed))
        with self.assertRaises(ValueError):
            self.rt.configure(replace(self.read), **valid)
        for fake in (None, replace(self.read), replace(self.read, capability=None)):
            with self.assertRaises(ValueError):
                self.rt.status(fake)
        self.assertEqual(self.rt.status(self.read), before)
        self.assertEqual(self.invoke(old).attempted, 2)

    def test_manager_revocation_and_owner_withdrawal_keep_audit_only(self):
        for h in self.chain:
            self.release(h)
        first, second = self.ready(), self.ready("second")
        self.rt.revoke(first.ticket.grant)
        with self.assertRaises(ValueError):
            self.invoke(first)
        self.manager.revoke(WRITER)
        self.assertFalse(self.rt.status(self.write).current)
        with self.assertRaises(ValueError):
            self.invoke(second)
        with self.assertRaises(ValueError):
            self.release(self.write, 2)
        for approved in (first, second):
            state = self.rt.inspect_state(self.owner, approved.ticket)
            self.assertFalse(state.active_grant)
            self.assertEqual(state.receipt.attempted, 0)
            self.assertEqual(len(self.rt.policy_for(self.owner, approved.ticket)), 2)

    def test_no_charge_for_cancelled_or_invalid_confirmation(self):
        for h in self.chain:
            self.release(h)
        first = self.ready()
        with self.assertRaises(ValueError):
            self.invoke(replace(first))
        changed = {**self.fields, self.write: {"brief": False}}
        with self.assertRaises(ValueError):
            self.rt.simulate(self.owner, first, changed)
        cancelled = self.rt.cancel(self.owner, first.ticket)
        self.assertIs(self.invoke(first), cancelled)
        self.assertEqual([self.rt.status(h).reserved for h in self.chain], [0, 0])

    def test_no_copy_or_child_policy_change(self):
        self.release(self.read)
        for clone in (copy, deepcopy):
            with self.assertRaisesRegex(TypeError, "process local"):
                clone(self.rt)
        with patch("os.getpid", return_value=-1):
            with self.assertRaisesRegex(ValueError, "process"):
                self.release(self.read, 2)
            with self.assertRaisesRegex(ValueError, "process"):
                self.rt.status(self.read)
        self.assertEqual(self.rt.status(self.read).policy.revision, 1)

    def test_failure_before_first_quarantine_mark_does_not_leak_budget(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .quarantine import Quarantine, _Batch

        with TemporaryDirectory() as folder:
            journal = Quarantine.provision(Path(folder) / "intent.db")
            self.rt = GovernedRuntime(self.manager, quarantine=journal)
            self.rt.publish(self.target)
            for h in self.chain:
                self.release(h)
            approval = self.ready()
            with patch.object(_Batch, "mark", side_effect=OSError), patch.object(api, "_mock_call") as sink:
                with self.assertRaises(OSError):
                    self.invoke(approval)
                sink.assert_not_called()
            self.assertEqual(self.rt.inspect(self.owner, approval.ticket).attempted, 0)
            self.assertEqual([self.rt.status(h).reserved for h in self.chain], [0, 0])
            self.assertEqual(self.invoke(approval).attempted, 2)
            self.assertEqual([self.rt.status(h).reserved for h in self.chain], [1, 1])

    def test_second_quarantine_mark_failure_keeps_whole_reservation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .quarantine import Quarantine, _Batch

        mark = _Batch.mark

        def fail_second(batch, index):
            if index == 1:
                raise OSError("interrupted")
            mark(batch, index)

        with TemporaryDirectory() as folder:
            journal = Quarantine.provision(Path(folder) / "intent.db")
            self.rt = GovernedRuntime(self.manager, quarantine=journal)
            self.rt.publish(self.target)
            for h in self.chain:
                self.release(h)
            approval = self.ready()
            with patch.object(_Batch, "mark", fail_second), patch.object(
                    api, "_mock_call", wraps=api._mock_call) as sink:
                with self.assertRaises(OSError):
                    self.invoke(approval)
                result = self.invoke(approval)
                self.assertEqual(sink.call_count, 1)
            self.assertEqual((result.status, result.attempted, len(result.completed)), ("unknown", 1, 1))
            self.assertEqual([self.rt.status(h).reserved for h in self.chain], [1, 1])

    def test_all_binary_limits_on_three_steps_from_one_provider(self):
        from itertools import product
        trio = api.Manifest("single", 1, (
            api.Capability("first", "lookup", (), ("input",)),
            api.Capability("middle", "transform", (), ("output",), ("input",)),
            api.Capability("last", "draft", (), ("document",), ("output",))))
        manager = api.CapabilityManager((trio,))
        manager.install("single", trio)
        steps = tuple(manager.resolve(k) for k in ("first", "middle", "last"))
        fields = {h: {} for h in steps}
        for limits in product((0, 1), repeat=3):
            with self.subTest(limits=limits):
                rt = GovernedRuntime(manager)
                rt.publish(self.target)
                for h, cap in zip(steps, limits, strict=True):
                    rt.configure(h, revision=1, audience=(self.owner,), limit=cap)
                permit = rt.grant(self.owner, self.target, steps)
                ticket = rt.preview(self.owner, permit, "op", ("document",), fields)
                approval = rt.confirm(self.owner, ticket, fields)
                with patch.object(api, "_mock_call", wraps=api._mock_call) as sink:
                    if all(limits):
                        self.assertEqual(rt.simulate(self.owner, approval, fields).attempted, 3)
                    else:
                        with self.assertRaisesRegex(ValueError, "budget"):
                            rt.simulate(self.owner, approval, fields)
                    self.assertEqual(sink.call_count, 3 if all(limits) else 0)
                self.assertEqual([rt.status(h).reserved for h in steps], [int(all(limits))] * 3)

    def test_quota_shared_by_audience_and_no_refill_after_disable(self):
        other = Principal("second", "room")
        for h in self.chain:
            self.rt.configure(h, revision=1, audience=(self.owner, other), limit=1)
        self.invoke(self.ready())
        self.owner = other
        with self.assertRaisesRegex(ValueError, "budget"):
            self.invoke(self.ready("second"))
        for h in self.chain:
            self.rt.configure(h, revision=2, audience=(), limit=0)
            self.release(h, revision=3, limit=1)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.invoke(self.ready("reopen"))
        for h in self.chain:
            self.release(h, revision=4, limit=2)
        self.assertEqual(self.invoke(self.ready("raised")).attempted, 2)
        self.assertEqual([self.rt.status(h).reserved for h in self.chain], [2, 2])
