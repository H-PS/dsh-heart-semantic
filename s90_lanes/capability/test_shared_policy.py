"""Multiple independent, trusted simulator sessions sharing one local policy file."""
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import api
from .runtime import Principal, Target
from .shared_policy import PolicyStore, SharedRuntime
from .test_contract import LOCAL, WRITER, REMOTE, UPGRADE


OWNER = Principal("subject", "space")
OTHER = Principal("neighbor", "space")
TARGET = Target("space", "document", 1)


class Client:
    def __init__(self, store, *, quarantine=None):
        self.manager = api.CapabilityManager((LOCAL, WRITER, REMOTE, UPGRADE))
        self.read, = self.manager.install("local", LOCAL)
        self.write, = self.manager.install("writer", WRITER)
        self.chain = self.read, self.write
        self.fields = {self.read: {"topic": "input_text"}, self.write: {"brief": False}}
        self.rt = SharedRuntime(self.manager, store=store, quarantine=quarantine)
        self.rt.publish(TARGET)

    def join(self, *, initial=False, revision=1, limit=1):
        register = self.rt.configure if initial else self.rt.attach
        register(self.read, revision=1, audience=(OWNER,), limit=3)
        register(self.write, revision=revision, audience=(OWNER,), limit=limit)
        return self

    def prepare(self, op="job"):
        grant = self.rt.grant(OWNER, TARGET, self.chain)
        ticket = self.rt.preview(OWNER, grant, op, ("card",), self.fields)
        return self.rt.confirm(OWNER, ticket, self.fields)

    def invoke(self, approval):
        return self.rt.simulate(OWNER, approval, self.fields)

    def counts(self):
        return tuple(self.rt.status(h).reserved for h in self.chain)


class SharedPolicy(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "policy.sqlite"
        self.store = PolicyStore.provision(self.path)
        self.first = Client(self.store).join(initial=True)

    def peer(self):
        return Client(PolicyStore(self.path, self.store.generation)).join()

    def test_exhausted_tail_stays_spent_after_reopen(self):
        a = self.first
        approved = a.prepare()
        result = a.invoke(approved)
        self.assertIs(a.invoke(approved), result)
        self.assertEqual(result.attempted, 2)
        b = self.peer()
        second = b.prepare()
        with patch.object(api, "_mock_call", wraps=api._mock_call) as calls:
            with self.assertRaisesRegex(ValueError, "budget"):
                b.invoke(second)
            calls.assert_not_called()
        self.assertEqual(b.counts(), (1, 1))
        self.assertEqual(b.rt.inspect(OWNER, second.ticket).attempted, 0)

    def test_remote_stop_and_reopen_invalidate_prior_approval(self):
        a, b = self.first, self.peer()
        old = b.prepare()
        a.rt.configure(a.write, revision=2, audience=(), limit=1)
        a.rt.configure(a.write, revision=3, audience=(OWNER,), limit=1)
        with self.assertRaisesRegex(ValueError, "policy"):
            b.invoke(old)
        self.assertFalse(b.rt.inspect_state(OWNER, old.ticket).active_grant)
        self.assertFalse(b.rt.status(b.write).enabled)
        self.assertEqual(b.counts(), (0, 0))
        self.assertEqual(b.rt.policy_for(OWNER, old.ticket)[1].revision, 1)

    def test_fresh_join_requires_exact_audience_definition_and_limits(self):
        a = self.first
        for revision, group, limit in [(1, (OTHER,), 1), (1, (OWNER,), 2), (2, (OWNER,), 1)]:
            with self.subTest(revision=revision, audience=group, limit=limit):
                b = Client(self.store)
                with self.assertRaisesRegex(ValueError, "policy"):
                    b.rt.attach(b.write, revision=revision, audience=group, limit=limit)
                with self.assertRaisesRegex(ValueError, "unconfigured"):
                    b.rt.status(b.write)
        alternate = replace(WRITER, capabilities=(replace(WRITER.capabilities[0], category="transform"),))
        manager = api.CapabilityManager((alternate,))
        handle, = manager.install(alternate.provider, alternate)
        rt = SharedRuntime(manager, store=self.store)
        with self.assertRaisesRegex(ValueError, "policy"):
            rt.attach(handle, revision=1, audience=(OWNER,), limit=1)
        self.assertEqual(a.counts(), (0, 0))

    def test_join_does_not_provision_or_republish(self):
        with self.assertRaisesRegex(ValueError, "stale rollout revision"):
            self.first.join()
        b = Client(self.store)
        with self.assertRaisesRegex(ValueError, "revision"):
            b.join(initial=True)
        target, = b.manager.install("remote", REMOTE)
        with self.assertRaisesRegex(ValueError, "policy"):
            b.rt.attach(target, revision=1, audience=(OWNER,), limit=3)
        self.assertEqual(b.rt.configure(target, revision=1, audience=(OWNER,), limit=3).revision, 1)

    def test_old_writer_cannot_replace_peer_update_and_can_catch_up(self):
        a, b = self.first, self.peer()
        old = b.prepare()
        a.rt.configure(a.write, revision=4, audience=(OTHER, OWNER), limit=1)
        with self.assertRaisesRegex(ValueError, "revision"):
            b.rt.configure(b.write, revision=3, audience=(OWNER,), limit=12)
        self.assertEqual(b.rt.status(b.write).policy.revision, 1)
        b.rt.attach(b.write, revision=4, audience=(OWNER, OTHER), limit=1)
        with self.assertRaisesRegex(ValueError, "policy"):
            b.invoke(old)
        self.assertEqual(b.invoke(b.prepare("new")).attempted, 2)
        self.assertEqual(a.counts(), (1, 1))

    def test_new_install_and_revision_preserve_amounts(self):
        a = self.first
        a.invoke(a.prepare())
        upgraded, = a.manager.install("local", UPGRADE)
        with self.assertRaises(ValueError):
            a.rt.attach(upgraded, revision=1, audience=(OWNER,), limit=3)
        a.rt.configure(upgraded, revision=2, audience=(OWNER,), limit=0)
        self.assertEqual(a.rt.status(upgraded).reserved, 1)
        self.assertFalse(a.rt.status(upgraded).available)
        a.rt.configure(upgraded, revision=3, audience=(OWNER,), limit=2)
        self.assertEqual(a.rt.status(upgraded).available, 1)

    def test_unknown_keeps_whole_reservation_without_replaying(self):
        a = self.first
        old = a.prepare()
        with patch.object(api, "_mock_call", side_effect=OSError) as calls:
            receipt = a.invoke(old)
            self.assertEqual((receipt.status, receipt.attempted), ("unknown", 1))
            self.assertIs(a.invoke(old), receipt)
            b = self.peer()
            with self.assertRaisesRegex(ValueError, "budget"):
                b.invoke(b.prepare())
            self.assertEqual(calls.call_count, 1)
        self.assertEqual(b.counts(), (1, 1))

    def test_failed_first_or_second_quarantine_mark(self):
        from .quarantine import Quarantine, _Batch
        q = Quarantine.provision(self.path.with_name("quarantine.sqlite"))
        client = Client(self.store, quarantine=q).join()
        confirmation = client.prepare()
        original = _Batch.mark
        for index in (0, 1):
            def fail(batch, at):
                if at == index:
                    raise OSError("simulated storage failure")
                return original(batch, at)

            with patch.object(_Batch, "mark", fail), self.assertRaises(OSError):
                client.invoke(confirmation)
            receipt = client.rt.inspect(OWNER, confirmation.ticket)
            self.assertEqual(receipt.attempted, index)
            self.assertEqual(self.first.counts(), (index, index))
        self.assertIs(client.invoke(confirmation), receipt)
        self.assertEqual(receipt.status, "unknown")

    def test_change_during_preflight_checks_all_granted_alternatives(self):
        from .quarantine import Quarantine
        from contextlib import contextmanager
        a = self.first
        q = Quarantine.provision(self.path.with_name("quarantine.sqlite"))
        b = Client(self.store, quarantine=q).join()
        unused_a, = a.manager.install("remote", REMOTE)
        unused_b, = b.manager.install("remote", REMOTE)
        a.rt.configure(unused_a, revision=1, audience=(OWNER,), limit=1)
        b.rt.attach(unused_b, revision=1, audience=(OWNER,), limit=1)
        grant = b.rt.grant(OWNER, TARGET, (*b.chain, unused_b))
        ticket = b.rt.preview(OWNER, grant, "job", ("card",),
                              {**b.fields, unused_b: {"topic": "spare"}},
                              sources={(b.write, "facts"): b.read})
        approval = b.rt.confirm(OWNER, ticket, b.fields)
        original = Quarantine.batch

        @contextmanager
        def pause(store, keys):
            with original(store, keys) as batch:
                a.rt.configure(unused_a, revision=2, audience=(), limit=1)
                yield batch

        with patch.object(Quarantine, "batch", pause), patch.object(api, "_mock_call") as calls:
            with self.assertRaisesRegex(ValueError, "policy"):
                b.invoke(approval)
            calls.assert_not_called()
        self.assertEqual(a.counts(), (0, 0))
        self.assertEqual(a.rt.status(unused_a).reserved, 0)
        self.assertEqual(b.invoke(b.prepare("independent")).attempted, 2)

    def test_closed_or_wrong_generation_cannot_restore_authority(self):
        from .quarantine import RecoveryError
        a = self.first
        approval = a.prepare()
        with self.assertRaises(FileExistsError):
            PolicyStore.provision(self.path)
        self.path.rename(self.path.with_suffix(".saved"))
        with self.assertRaises(RecoveryError):
            a.invoke(approval)
        self.assertFalse(self.path.exists())
        other = PolicyStore.provision(self.path)
        Client(other).join(initial=True)
        with self.assertRaisesRegex(RecoveryError, "generation"):
            a.invoke(approval)
        with self.assertRaises(RecoveryError):
            a.rt.configure(a.write, revision=2, audience=(), limit=0)
        self.assertEqual(a.rt.inspect(OWNER, approval.ticket).attempted, 0)
        self.assertEqual(a.rt.policy_for(OWNER, approval.ticket)[1].revision, 1)

    def test_corrupt_book_or_extra_schema_stops_before_dispatch(self):
        import sqlite3
        from contextlib import closing
        from .quarantine import RecoveryError
        a = self.first
        approval = a.prepare()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE unrelated(x)")
            db.commit()
            with self.assertRaisesRegex(RecoveryError, "schema"):
                a.invoke(approval)
            db.execute("DROP TABLE unrelated")
            db.execute("UPDATE policies SET data=zeroblob(length(data))")
            db.commit()
        with self.assertRaisesRegex(RecoveryError, "damaged"):
            a.invoke(approval)
        self.assertEqual(a.rt.inspect(OWNER, approval.ticket).attempted, 0)

    def test_no_actor_target_arguments_or_approval_in_storage(self):
        a = self.first
        a.invoke(a.prepare("unshared_approval"))
        raw = self.path.read_bytes()
        for word in (OWNER.actor, OWNER.space, TARGET.name, "input_text", "unshared_approval"):
            self.assertNotIn(word.encode(), raw)
        peer = self.peer()
        self.assertFalse(peer.rt._grants)
        self.assertFalse(peer.rt._journal)

    def test_independent_processes_compete_for_last_slot(self):
        ctx = multiprocessing.get_context("spawn")
        # Barrier uses an arena outside the audited temporary directory on
        # Linux. Keep every worker waiting until all three have confirmed.
        workers = []
        channels = []
        try:
            for _ in range(3):
                parent, child = ctx.Pipe()
                channels.append(parent)
                with child:
                    worker = ctx.Process(target=_compete, args=(self.store, child))
                    worker.start()
                    workers.append(worker)
            for channel in channels:
                self.assertTrue(channel.poll(15))
                self.assertEqual(channel.recv(), "confirmed")
            for channel in channels:
                channel.send("start")
            for worker in workers:
                worker.join(25)
                self.assertEqual(worker.exitcode, 0)
            self.assertEqual(sorted(channel.recv() for channel in channels), [0, 0, 2])
        finally:
            for channel in channels:
                channel.close()
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                worker.join()
                worker.close()
        self.assertEqual(self.first.counts(), (1, 1))

    def test_process_exit_before_or_after_commit_never_refills(self):
        ctx = multiprocessing.get_context("spawn")
        for event, code in (("before", 61), ("reserved", 62), ("inside", 63)):
            with self.subTest(event=event):
                store = PolicyStore.provision(self.path.with_name(event))
                a = Client(store).join(initial=True)
                child = ctx.Process(target=_crash, args=(store, event))
                child.start()
                child.join(25)
                self.assertEqual(child.exitcode, code)
                if event == "before":
                    self.assertEqual(a.counts(), (0, 0))
                    self.assertEqual(a.invoke(a.prepare()).attempted, 2)
                else:
                    with self.assertRaisesRegex(ValueError, "budget"):
                        a.invoke(a.prepare())
                self.assertEqual(a.counts(), (1, 1))

    def test_cutover_cannot_interleave_with_an_admitted_batch(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        a, b = self.first, self.peer()
        approval = b.prepare()
        next_approval = b.prepare("later")
        attempt, finish = Event(), Event()
        original = api._mock_call

        def disable():
            attempt.set()
            a.rt.configure(a.write, revision=2, audience=(), limit=1)
            finish.set()

        def observe(*args, **kwargs):
            if args[0] is b.read:
                previously.append(pool.submit(disable))
                self.assertTrue(attempt.wait(5))
                self.assertFalse(finish.wait(0.05))
            self.assertFalse(finish.is_set())
            return original(*args, **kwargs)

        previously = []
        with ThreadPoolExecutor(max_workers=1) as pool, patch.object(api, "_mock_call", observe):
            self.assertEqual(b.invoke(approval).attempted, 2)
            previously[0].result(timeout=5)
        self.assertTrue(finish.is_set())
        with self.assertRaisesRegex(ValueError, "policy"):
            b.invoke(next_approval)
        self.assertEqual(b.rt.inspect(OWNER, approval.ticket).attempted, 2)
        self.assertEqual(b.counts(), (1, 1))

    def test_atomic_capacity_failure_and_disabled_member(self):
        from .quarantine import RecoveryError
        from . import shared_policy
        a = self.first
        h, = a.manager.install("remote", REMOTE)
        with patch.object(shared_policy, "_MAX_SLOTS", 2):
            with self.assertRaisesRegex(RecoveryError, "full"):
                a.rt.configure(h, revision=1, audience=(OWNER,), limit=1)
            with self.assertRaisesRegex(ValueError, "unconfigured"):
                a.rt.status(h)
            a.rt.configure(a.write, revision=2, audience=(), limit=0)
            with self.assertRaisesRegex(ValueError, "rollout"):
                a.prepare()
            self.assertEqual(a.counts(), (0, 0))

    def test_policy_boundaries_do_not_replace_the_last_release(self):
        a = self.first
        for rev, limit in [(True, 1), (2, False), (2, -1), (1 << 63, 1), (2, 1 << 63)]:
            with self.subTest(rev=rev, limit=limit), self.assertRaises(ValueError):
                a.rt.configure(a.write, revision=rev, audience=(OWNER,), limit=limit)
        b = self.peer()
        self.assertEqual(a.invoke(a.prepare()).attempted, 2)
        self.assertEqual(b.counts(), (1, 1))
        with self.assertRaisesRegex(ValueError, "store required"):
            SharedRuntime(a.manager, store=None)

    def test_symlink_and_missing_row_do_not_trigger_creation(self):
        import sqlite3
        from contextlib import closing
        from .quarantine import RecoveryError
        link = self.path.with_name("link")
        link.symlink_to(self.path)
        with self.assertRaises(RecoveryError):
            Client(PolicyStore(link, self.store.generation)).join()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("DELETE FROM policies")
            db.commit()
        with self.assertRaises(RecoveryError):
            self.peer()
        with self.assertRaises(RecoveryError):
            Client(self.store).join(initial=True)


def _compete(store, channel):
    with channel:
        client = Client(store).join()
        approved = client.prepare()
        channel.send("confirmed")
        if not channel.poll(15) or channel.recv() != "start":
            raise RuntimeError("missing simultaneous start")
        try:
            attempts = client.invoke(approved).attempted
        except ValueError as exc:
            if str(exc) != "plan exceeds shared budget":
                raise
            attempts = client.rt.inspect(OWNER, approved.ticket).attempted
        channel.send(attempts)


def _crash(store, event):
    from .shared_policy import _Snapshot
    client = Client(store).join()
    approved = client.prepare()
    save = _Snapshot.save

    def interrupted(snapshot):
        if event == "before":
            os._exit(61)
        save(snapshot)
        if event == "reserved":
            os._exit(62)

    def inside(*args, **kwargs):
        os._exit(63)

    with patch.object(_Snapshot, "save", interrupted), patch.object(api, "_mock_call", inside):
        client.invoke(approved)
