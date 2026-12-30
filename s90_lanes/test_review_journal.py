"""An observed prefix alone does not say which edition the reviewer published."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from scripts.calibrate_evolution_group import BASE, NOW, REVIEWER, journal, revoked, roster
from scripts.feedback_group_cases import counts
from s90_integrated.schema import ContractError
from s90_lanes.feedback_watermark import provision


class JournalTests(TestCase):
    def setUp(self):
        from s90_lanes.review_journal import provision_journal
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.progress = Path(temp.name) / "progress"
        self.path = Path(temp.name) / "editions"
        self.creation = provision(self.progress, **roster())
        self.binding = dict(roster(), audience="left", reviewer=REVIEWER,
                            initial_traits=BASE["initial_traits"])
        self.key, self.floor = provision_journal(self.path, self.progress, self.creation, **self.binding)
        self.rows = journal()

    def open(self, floor=None, **binding):
        from s90_lanes.review_journal import JournaledReview
        return JournaledReview(self.path, self.key, self.progress, self.creation,
                               floor=self.floor if floor is None else floor, **(self.binding | binding))

    def read(self, book, command=None, *, rows=None, now=NOW):
        source = self.rows if rows is None else rows
        return book.project(source, through=counts(source), now_utc=now, command=command)

    def commands(self, book):
        state = self.read(book)
        base = dict(reviewer=REVIEWER, review_session=state["review_session"],
                    proposal=state["pending"][0]["id"])
        return dict(base, action="review", decision="approve"), dict(base, action="publish")

    def publish(self):
        book = self.open()
        review, publish = self.commands(book)
        self.read(book, review)
        view = self.read(book, publish)
        self.assertEqual(view["current"]["revision"], 2)
        return book, view

    def test_reopen_after_publication_and_lost_reply(self):
        book, published = self.publish()
        reader = self.open()
        restored = self.read(reader)
        self.assertEqual(restored["current"]["revision"], 2)
        self.assertEqual(restored["current"], published["current"])
        self.assertEqual(restored["timeline"], published["timeline"])
        self.assertFalse(restored["pending"])
        self.assertEqual(restored["receipt"], published["receipt"])
        self.assertNotEqual(restored["review_session"], published["review_session"])
        with self.assertRaises(ContractError):
            self.read(book)

    def test_departed_session_cannot_transfer_approval(self):
        original = self.open()
        approve, publish = self.commands(original)
        prior = self.read(original, approve)
        fresh = self.open(prior["receipt"])
        new_review, new_publish = self.commands(fresh)
        for book, cmd in ((original, publish), (fresh, publish), (fresh, new_publish)):
            with self.assertRaises(ContractError):
                self.read(book, cmd)
        self.read(fresh, new_review)
        view = self.read(fresh, new_publish)
        with self.assertRaises(ContractError):
            self.read(fresh, new_publish)
        self.assertEqual(self.read(self.open(view["receipt"]))["current"], view["current"])

    def test_manual_rollback_stays_retired(self):
        book, published = self.publish()
        rollback = dict(action="rollback", edition="edition-1", reviewer=REVIEWER,
                        review_session=published["review_session"])
        after = self.read(book, rollback)
        restored = self.read(self.open(after["receipt"]))
        self.assertEqual(restored["current"]["revision"], 3)
        self.assertEqual(restored["current"], after["current"])
        self.assertEqual(after["current"]["reason"], "manual")
        self.assertFalse(restored["pending"])

    def test_withdrawal_during_downtime_is_applied_before_return(self):
        _, published = self.publish()
        newer = revoked(self.rows, "left")
        reader = self.open(published["receipt"])
        result = self.read(reader, rows=newer)
        self.assertEqual(result["current"]["revision"], 3)
        self.assertEqual(result["current"]["reason"], "support_retired")
        self.assertEqual(result["current"]["traits"], BASE["initial_traits"])
        fresh = self.open(result["receipt"])
        with self.assertRaises(ContractError):
            self.read(fresh)
        self.assertEqual(self.read(fresh, rows=newer)["current"], result["current"])

    def test_latest_external_receipt_blocks_rollback_of_intact_database(self):
        book = self.open()
        approve, publish = self.commands(book)
        early = self.read(book, approve)
        old = self.path.read_bytes()
        late = self.read(book, publish)
        self.assertNotEqual(early["receipt"], late["receipt"])
        self.path.write_bytes(old)
        with self.assertRaisesRegex(ContractError, "receipt mismatch"):
            self.open(late["receipt"])
        with self.assertRaisesRegex(ContractError, "receipt mismatch"):
            self.read(book)
        # A host that also loses its latest receipt cannot detect both losses.
        self.assertEqual(self.read(self.open(early["receipt"]))["current"]["revision"], 1)

    def test_rejection_survives_recovery(self):
        book = self.open()
        approve, publish = self.commands(book)
        state = self.read(book, dict(approve, decision="reject"))
        fresh = self.open(state["receipt"])
        again = self.read(fresh)
        self.assertEqual(again["timeline"], state["timeline"])
        self.assertFalse(again["pending"])
        for command in (approve, publish):
            with self.assertRaises(ContractError):
                self.read(fresh, dict(command, review_session=again["review_session"]))

    def test_missing_wrong_or_corrupt_file_does_not_create_an_empty_history(self):
        from s90_lanes.review_journal import provision_journal
        import sqlite3
        _, after = self.publish()
        with self.assertRaises(FileExistsError):
            provision_journal(self.path, self.progress, self.creation, **self.binding)
        for changes in (dict(audience="right"), dict(reviewer="other"),
                        dict(initial_traits=dict(tone="warm", length="normal"))):
            with self.assertRaises(ContractError):
                self.open(after["receipt"], **changes)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE editions SET data=?", (b"[]",))
        db.close()
        with self.assertRaises(ContractError):
            self.open()
        self.path.unlink()
        with self.assertRaises(ContractError):
            self.open()
        self.assertFalse(self.path.exists())

    def test_approval_requires_current_reviewer_and_valid_support(self):
        from scripts.calibrate_evolution_feedback import DAY
        book = self.open()
        approve, publish = self.commands(book)
        for bad in (dict(approve, reviewer="unrelated"), dict(approve, decision=False),
                    dict(approve, extra="approve"), publish):
            with self.assertRaises(ContractError):
                self.read(book, bad)
        self.read(book, approve)
        with self.assertRaises(ContractError):
            self.read(book, publish, now=30*DAY)
        fresh = self.open()
        with self.assertRaises(ContractError):
            self.read(fresh)
        self.assertFalse(self.read(fresh, now=30*DAY)["pending"])

    def test_peer_cannot_vote_or_erase_a_publish(self):
        _, state = self.publish()
        peer = revoked(self.rows, "right")
        fresh = self.open(state["receipt"])
        with self.assertRaises(ContractError):
            self.read(fresh, rows={"right": peer["right"]})
        with self.assertRaises(ContractError):
            self.read(fresh)
        self.assertEqual(self.read(fresh, rows=peer)["current"], state["current"])
        self.assertNotIn("right", str(self.read(fresh, rows=peer)))
        for text in ("慢慢说", "喜欢", "right"):
            self.assertNotIn(text.encode(), self.path.read_bytes())

    def test_session_replaced_during_replay_cannot_commit(self):
        from unittest.mock import patch
        book = self.open()
        approve, publish = self.commands(book)
        self.read(book, approve)
        validate = book._reader._validate
        new = []

        def replace(rows, now):
            validate(rows, now)
            new.append(self.open())

        with patch.object(book._reader, "_validate", replace):
            with self.assertRaisesRegex(ContractError, "superseded review writer"):
                self.read(book, publish)
        self.assertEqual(self.read(new[0])["current"]["revision"], 1)
        self.assertTrue(self.read(new[0])["pending"])

    def test_peer_progress_during_replay_cannot_commit(self):
        from s90_lanes.evolution_group import GroupFeedbackEvolution
        from unittest.mock import patch
        book = self.open()
        approve, publish = self.commands(book)
        self.read(book, approve)
        peer = GroupFeedbackEvolution(self.progress, self.creation,
                                      **dict(self.binding, audience="right"))
        newer = revoked(self.rows, "right")
        validate = book._reader._validate

        def advance(rows, now):
            validate(rows, now)
            self.read(peer, rows=newer)

        with patch.object(book._reader, "_validate", advance):
            with self.assertRaisesRegex(ContractError, "superseded review group"):
                self.read(book, publish)
        self.assertEqual(self.read(book, rows=newer)["current"]["revision"], 1)
        self.assertEqual(self.read(book, publish, rows=newer)["current"]["revision"], 2)

    def test_a_read_is_idempotent_and_a_full_log_never_truncates(self):
        from unittest.mock import patch
        book = self.open()
        approve, publish = self.commands(book)
        before = self.read(book, approve)
        with patch("s90_lanes.review_journal._MAX_EVENTS", 2):
            self.assertEqual(self.read(book), before)
            with self.assertRaisesRegex(ContractError, "journal full"):
                self.read(book, publish)
            fresh = self.open(before["receipt"])
            self.assertEqual(self.read(fresh)["current"]["revision"], 1)
            self.assertTrue(self.read(fresh)["pending"])

    def test_peer_prefix_bound_even_if_group_progress_is_replaced(self):
        # Deliberately replace the *progress* file, retaining the journal.
        original = self.progress.read_bytes()
        _, published = self.publish()
        self.progress.write_bytes(original)
        self.rows["right"][4]["occasion"] = "elsewhere"
        book = self.open(published["receipt"])
        with self.assertRaisesRegex(ContractError, "edition prefix changed"):
            self.read(book)

    def test_pre_publish_rollback_of_progress_does_not_allow_an_old_clock(self):
        initial = self.progress.read_bytes()
        book, _ = self.publish()
        latest = self.read(book, now=NOW+1)
        self.progress.write_bytes(initial)
        with self.assertRaises(ContractError):
            self.read(self.open(latest["receipt"]))

    def test_restart_at_expiry_auto_retires_but_does_not_rewind(self):
        from scripts.calibrate_evolution_feedback import DAY
        _, published = self.publish()
        current = self.read(self.open(published["receipt"]), now=30*DAY)
        self.assertEqual(current["current"]["revision"], 3)
        self.assertEqual(current["current"]["reason"], "support_retired")
        fresh = self.open(current["receipt"])
        with self.assertRaises(ContractError):
            self.read(fresh)
        self.assertEqual(self.read(fresh, now=30*DAY)["current"], current["current"])
