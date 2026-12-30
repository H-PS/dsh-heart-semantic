"""A successful projection is reusable only at the exact committed cut."""
from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch

from scripts.calibrate_evolution_feedback import DAY
from s90_integrated.schema import ContractError
from s90_lanes import review_journal as ledger, test_review_journal as prior
from s90_lanes.review_journal import ResidentReview


class ResidentTests(TestCase):
    setUp = prior.JournalTests.setUp
    read = prior.JournalTests.read
    commands = prior.JournalTests.commands
    publish = prior.JournalTests.publish

    def open(self, floor=None):
        return ResidentReview(self.path, self.key, self.progress, self.creation,
                              floor=self.floor if floor is None else floor, **self.binding)

    def test_exact_cut_skips_history_but_rechecks_every_member(self):
        book, published = self.publish()
        with (patch.object(ledger, "_replay", wraps=ledger._replay) as replay,
              patch.object(book._reader, "_validate", wraps=book._reader._validate) as validate):
            self.assertEqual(self.read(book), published)
            for step in range(1, 9):
                latest = self.read(book, now=prior.NOW + step)
                self.assertEqual(latest["current"], published["current"])
                self.assertTrue(latest["receipt"].startswith(f"{3+step}:"))
            replay.assert_not_called()
            self.assertEqual(validate.call_count, 9)
            restored = self.read(self.open(latest["receipt"]), now=prior.NOW + 8)
            self.assertEqual(restored["receipt"], latest["receipt"])
            self.assertEqual(restored["timeline"], latest["timeline"])
            replay.assert_called_once()

    def test_original_writer_also_rejects_inherited_handle(self):
        book = prior.JournalTests.open(self)
        self._check_process(book)

    def test_inherited_handle_cannot_spend_approval(self):
        self._check_process(self.open())

    def _check_process(self, book):
        approve, publish = self.commands(book)
        self.read(book, approve)
        with patch("os.getpid", return_value=-1):
            with self.assertRaisesRegex(ContractError, "reopen"):
                self.read(book, publish)
        self.assertEqual(self.read(book, publish)["current"]["revision"], 2)

    def test_missing_member_invalidates_resident_before_redelivery(self):
        book, state = self.publish()
        with self.assertRaises(ContractError):
            self.read(book, rows={"left": self.rows["left"]})
        self.assertIsNone(book._resident)
        self.assertEqual(self.read(book), state)

    def test_replaced_progress_cannot_substitute_same_length_peer(self):
        empty = self.progress.read_bytes()
        book, _ = self.publish()
        self.progress.write_bytes(empty)
        self.rows["right"][4]["occasion"] = "other"
        with self.assertRaisesRegex(ContractError, "edition prefix changed"):
            self.read(book)

    def test_replaced_progress_cannot_turn_back_time(self):
        empty = self.progress.read_bytes()
        book, _ = self.publish()
        self.read(book, now=prior.NOW + 1)
        self.progress.write_bytes(empty)
        with self.assertRaises(ContractError):
            self.read(book)

    def test_warm_expiry_and_redelivery(self):
        book, _ = self.publish()
        expired = self.read(book, now=30*DAY)
        self.assertEqual(expired["current"]["reason"], "support_retired")
        self.assertEqual(self.read(book, now=30*DAY), expired)
        self.assertEqual(self.read(self.open(expired["receipt"]), now=30*DAY)["current"],
                         expired["current"])

    def test_warm_reader_rechecks_retraction_without_a_command(self):
        book, published = self.publish()
        peer = prior.revoked(self.rows, "right")
        later = self.read(book, rows=peer)
        self.assertEqual(later["current"], published["current"])
        self.assertNotEqual(later["receipt"], published["receipt"])
        final = prior.revoked(peer, "left")
        retired = self.read(book, rows=final)
        self.assertEqual(retired["current"]["revision"], 3)
        self.assertEqual(retired["current"]["reason"], "support_retired")
        with self.assertRaises(ContractError):
            self.read(book, rows=peer)
        self.assertEqual(self.read(book, rows=final), retired)

    def test_unspent_approval_dies_on_reopen(self):
        book = self.open()
        approve, publish = self.commands(book)
        state = self.read(book, approve)
        fresh = self.open(state["receipt"])
        with self.assertRaisesRegex(ContractError, "superseded review writer"):
            self.read(book, publish)
        restored = self.read(fresh)
        self.assertEqual(restored["current"]["revision"], 1)
        with self.assertRaisesRegex(ContractError, "approved review required"):
            self.read(fresh, dict(publish, review_session=restored["review_session"]))
        self.assertEqual(self.read(fresh), restored)

    def _interrupt(self, after):
        book = self.open()
        approve, publish = self.commands(book)
        before = self.read(book, approve)
        database = ledger._database

        @contextmanager
        def interrupt(path):
            with database(path) as db:
                yield db
                if not db.total_changes:
                    return
                if not after:
                    raise RuntimeError("before")
            raise RuntimeError("after")

        with patch.object(ledger, "_database", interrupt):
            with self.assertRaisesRegex(RuntimeError, "after" if after else "before"):
                self.read(book, publish)
        self.assertIsNone(book._resident)
        self.assertEqual(book._floor, before["receipt"])
        restored = self.read(book)
        self.assertEqual(restored["current"]["revision"], 1 + int(after))
        self.assertEqual(restored["receipt"] == before["receipt"], not after)
        if not after:
            restored = self.read(book, publish)
        with self.assertRaises(ContractError):
            self.read(book, publish)
        self.assertEqual(self.read(book), restored)

    def test_failed_publish_leaves_no_mutated_book(self):
        self._interrupt(False)

    def test_lost_response_replays_the_longer_history(self):
        self._interrupt(True)

    def test_last_recheck_still_rejects_peer_or_writer_races(self):
        for method in (prior.JournalTests.test_peer_progress_during_replay_cannot_commit,
                       prior.JournalTests.test_session_replaced_during_replay_cannot_commit):
            with self.subTest(method=method.__name__):
                self.setUp()
                method(self)

    def test_cannot_alias_inflight_book_across_failed_publish(self):
        from copy import copy, deepcopy
        book = self.open()
        approve, publish = self.commands(book)
        state = self.read(book, approve)
        for clone in (copy, deepcopy):
            with self.assertRaises(TypeError):
                clone(book)
        with patch.object(ledger, "_MAX_EVENTS", 2):
            with self.assertRaisesRegex(ContractError, "journal full"):
                self.read(book, publish)
        self.assertEqual(self.read(book), state)

    def test_longer_committed_journal_overrides_an_old_projection(self):
        book = self.open()
        approve, publish = self.commands(book)
        before = self.read(book, approve)
        # Build a second valid book from the same durable prefix. This
        # simulates losing an acknowledgement with an earlier view in RAM.
        with ledger._store(self.path, book._identity, book._floor) as (_, _, events):
            old = ledger._replay(book._reader, self.rows, events)
        published = self.read(book, publish)
        book._resident = old
        book._floor = before["receipt"]
        self.assertEqual(self.read(book), published)
