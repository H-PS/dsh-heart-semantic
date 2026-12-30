"""The host owns the current epoch, delivery lock and latest publication separately."""
from threading import Lock, RLock
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import personality_epoch as epoch
from s90_lanes.integration import association
from scripts.replay_personality_recovery import CONFIG, deliveries, session


class DeliveryTests(TestCase):
    def setUp(self):
        clock = patch.object(association, "monotonic", return_value=30)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.journal = [r for r, _ in deliveries(8, "keep", True)]
        self.live = session()
        for row in self.journal[:2]:
            self.live.begin(**row)
        self.raw = self.live.checkpoint()
        self.head = epoch.pin(self.raw, epoch=3)
        self.domain = 3
        self.lock = Lock()
        self.saved = []

    def read_epoch(self):
        self.assertTrue(self.lock.locked())
        return self.domain

    def read_pin(self):
        self.assertTrue(self.lock.locked())
        return self.head

    def publish(self, previous, domain, raw):
        self.assertTrue(self.lock.locked())
        self.assertEqual((previous, domain), (self.head, self.domain))
        self.head = epoch.pin(raw, epoch=domain)
        self.saved.append(raw)
        return True

    def resume(self, **override):
        from s90_lanes import personality_delivery
        settings = dict(CONFIG, source_epoch=3, read_epoch=self.read_epoch, read_pin=self.read_pin,
                        publish=self.publish, delivery_lock=self.lock)
        return personality_delivery.resume(self.raw, **(settings | self.journal[1] | override))

    def test_head_or_clock_moved_after_resume(self):
        for change in ("head", "domain"):
            restored = self.resume()
            old = self.head, self.domain
            if change == "head":
                self.head = epoch.pin(self.raw, epoch=4)
            else:
                self.domain += 1
            with self.subTest(change=change), self.assertRaises(ContractError):
                restored.begin(**self.journal[2])
            self.head, self.domain = old
            with self.assertRaises(ContractError):
                restored.begin(**self.journal[2])
        self.assertFalse(self.saved)

    def test_migrate_publish_and_continue_once(self):
        self.domain = 4
        self.clock.return_value = 2
        restored = self.resume()
        self.assertEqual(len(self.saved), 1)
        self.assertEqual(self.head, epoch.pin(self.saved[0], epoch=4))
        self.assertNotEqual(self.head, epoch.pin(self.raw, epoch=3))
        self.assertIsNone(restored.begin(**self.journal[1]))
        self.assertEqual(len(self.saved), 1)
        for args in self.journal[2:]:
            with patch.object(association, "monotonic", return_value=30):
                expected = self.live.begin(**args)
            self.assertEqual(restored.begin(**args), expected)
        self.assertEqual(len(self.saved), len(self.journal)-1)
        self.assertIsNone(restored.begin(**self.journal[-1]))
        self.assertFalse(self.lock.locked())

    def test_reject_false_confirmation_missing_readback_and_late_replacement(self):
        def lost(old, domain, raw):
            self.publish(old, domain, raw)
            return 1

        def replaced(old, domain, raw):
            self.publish(old, domain, raw)
            self.domain += 1
            return True

        for publish in (lost, replaced, lambda *a: True, lambda *a: False):
            self.domain = 3
            self.head = epoch.pin(self.raw, epoch=3)
            resumed = self.resume(publish=publish)
            with self.subTest(publish=publish), self.assertRaises(ContractError):
                resumed.begin(**self.journal[2])
            self.assertFalse(self.lock.locked())
            with self.assertRaises(ContractError):
                resumed.begin(**self.journal[2])

    def test_lock_shared_across_read_assembly_publish_and_reentry(self):
        def reenter(*args):
            with self.assertRaisesRegex(ContractError, "serialize"):
                self.resume()
            with self.assertRaisesRegex(ContractError, "serialize"):
                restored.begin(**self.journal[2])
            return self.publish(*args)

        restored = self.resume(publish=reenter)
        with self.lock:
            with self.assertRaisesRegex(ContractError, "serialize"):
                restored.begin(**self.journal[2])
            with self.assertRaisesRegex(ContractError, "serialize"):
                self.resume()
        self.assertEqual(restored.begin(**self.journal[2]), self.live.begin(**self.journal[2]))
        self.assertEqual(len(self.saved), 1)

    def test_transient_style_change_at_entry_cannot_be_published(self):
        # The host temporarily substitutes a valid but different turn during
        # the first head read, then restores the original before publication.
        row = self.journal[2]["decisions"][-1]
        self.assertEqual(row["length"], "brief")
        lengths = iter(())

        def read():
            row["length"] = next(lengths, "brief")
            return self.read_pin()

        restored = self.resume(read_pin=read)
        lengths = iter(("normal", "brief"))
        with self.assertRaises(ContractError):
            restored.begin(**self.journal[2])
        self.assertEqual(self.saved, [])

    def test_invalid_host_and_nonfinite_input_fail_closed(self):
        for key, value in (("delivery_lock", RLock()), ("read_epoch", None),
                           ("publish", True), ("read_pin", self.head),
                           ("read_epoch", lambda: True), ("read_epoch", lambda: 3.0)):
            with self.subTest(key=key), self.assertRaises(ContractError):
                self.resume(**{key: value})
        self.journal[1]["activities"][0]["impact"] = float("nan")
        with self.assertRaises(ContractError):
            self.resume()
        self.assertFalse(self.lock.locked())
        self.assertFalse(self.saved)

    def test_competing_cursors_are_serialized_and_loser_must_reload(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        entered = Event()
        finish = Event()

        def delayed(*args):
            entered.set()
            self.assertTrue(finish.wait(5))
            return self.publish(*args)

        first = self.resume(publish=delayed)
        second = self.resume()
        with ThreadPoolExecutor(max_workers=1) as worker:
            job = worker.submit(first.begin, **self.journal[2])
            try:
                self.assertTrue(entered.wait(5))
                self.assertFalse(job.done())
                with self.assertRaisesRegex(ContractError, "serialize"):
                    second.begin(**self.journal[2])
            finally:
                finish.set()
            self.assertEqual(job.result(timeout=5), self.live.begin(**self.journal[2]))
        with self.assertRaisesRegex(ContractError, "stale"):
            second.begin(**self.journal[2])
        self.assertEqual(len(self.saved), 1)

    def test_unconfirmed_migration_keeps_the_cursor_private(self):
        self.domain = 4
        self.clock.return_value = 2
        with self.assertRaisesRegex(ContractError, "unconfirmed"):
            self.resume(publish=lambda *a: False)
        self.assertFalse(self.lock.locked())
        self.assertFalse(self.saved)
        self.journal[1]["messages"][0]["expires_at"] = 100
        with self.assertRaisesRegex(ContractError, "deadline"):
            self.resume()
        self.assertFalse(self.saved)

    def test_lost_ack_requires_recovery_from_confirmed_bytes(self):
        def interrupted(*args):
            self.publish(*args)
            raise OSError("ack lost")

        restored = self.resume(publish=interrupted)
        with self.assertRaises(OSError):
            restored.begin(**self.journal[2])
        with self.assertRaisesRegex(ContractError, "reload"):
            restored.begin(**self.journal[2])
        with self.assertRaisesRegex(ContractError, "stale"):
            self.resume()
        self.raw = self.saved[-1]
        recovered = self.resume(**self.journal[2])
        self.assertIsNone(recovered.begin(**self.journal[2]))
        self.assertEqual(len(self.saved), 1)

    def test_journal_or_domain_changes_during_publication(self):
        def publish(*args):
            self.publish(*args)
            self.journal[2]["messages"][-1]["allow_context"] = 1
            return True

        live = self.resume(publish=publish)
        with self.assertRaisesRegex(ContractError, "journals"):
            live.begin(**self.journal[2])
        self.assertEqual(len(self.saved), 1)
        with self.assertRaisesRegex(ContractError, "reload"):
            live.begin(**self.journal[2])

    def test_read_back_the_new_pin_even_after_true(self):
        def discarded(*args):
            return True

        restored = self.resume(publish=discarded)
        with self.assertRaisesRegex(ContractError, "stale personality head"):
            restored.begin(**self.journal[2])
        self.assertFalse(self.saved)
