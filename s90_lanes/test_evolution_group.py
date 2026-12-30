"""Group progress must be current before a private review can take effect."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.calibrate_evolution_feedback import BASE, DAY, NOW, REVIEWER
from scripts.calibrate_evolution_group import calibration, journal, private, revoked, roster
from scripts.feedback_group_cases import counts
from s90_integrated.schema import ContractError
from s90_lanes.feedback_watermark import provision


class ReviewTests(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "reviews.db"
        self.creation = provision(self.path, **roster())
        self.rows = journal()

    def open_book(self, audience="left", **changes):
        from s90_lanes.evolution_group import GroupFeedbackEvolution
        options = dict(roster(), audience=audience, reviewer=REVIEWER,
                       initial_traits=BASE["initial_traits"])
        return GroupFeedbackEvolution(self.path, self.creation, **dict(options, **changes))

    def read(self, book, rows=None, now=NOW, through=None, command=None):
        records = self.rows if rows is None else rows
        return book.project(records, through=counts(records) if through is None else through,
                            now_utc=now, command=command)

    def commands(self, book):
        state = self.read(book)
        cmd = dict(reviewer=REVIEWER, review_session=state["review_session"],
                   proposal=state["pending"][0]["id"])
        return dict(cmd, action="review", decision="approve"), dict(cmd, action="publish")

    def test_calibrated_parent_and_complete_group(self):
        self.assertEqual(dict(calibration()), dict(complete=True, stale_peer=True,
                                                   collision=True, relabel=True))
        book = self.open_book()
        view = self.read(book)
        self.assertEqual(view["pending"], private("left").project(
            self.rows["left"], through=14, now_utc=NOW)["pending"])
        self.assertNotIn("right", str(view))
        self.assertNotIn("慢慢说", str(view))
        approve, publish = self.commands(book)
        with self.assertRaises(ContractError):
            self.read(book, command=publish)
        self.assertEqual(self.read(book, command=approve)["current"]["revision"], 1)
        self.assertEqual(self.read(book, command=publish)["current"]["revision"], 2)
        with self.assertRaises(ContractError):
            self.read(book, command=publish)
        newer = revoked(self.rows, "left")
        after = self.read(book, newer)
        self.assertEqual(after["current"]["rollback_of"], "edition-2")
        self.assertEqual(self.read(book, newer), after)

    def test_peer_undo_blocks_stale_publication_until_complete(self):
        book = self.open_book()
        approve, publish = self.commands(book)
        self.read(book, command=approve)
        current = revoked(self.rows, "right")
        self.assertFalse(self.read(self.open_book("right"), current)["pending"])
        for reader in book, self.open_book():
            with self.assertRaises(ContractError):
                self.read(reader, command=publish)
        self.assertEqual(self.read(book, current)["current"]["revision"], 1)
        self.assertEqual(self.read(book, current, command=publish)["current"]["revision"], 2)

    def test_conflict_in_invalidated_receipt_fails_whole_group(self):
        rows = journal(case="invalid")
        rows["right"][4]["evidence"] = rows["left"][4]["evidence"]
        with self.assertRaisesRegex(ContractError, "ownership"):
            self.read(self.open_book(), rows)

    def test_relabel_on_reopen_is_rejected_even_for_peer(self):
        self.read(self.open_book())
        changed = journal()
        changed["left"][4]["occasion"] = "elsewhere"
        with self.assertRaises(ContractError):
            self.read(self.open_book("right"), changed)
        self.assertTrue(self.read(self.open_book())["pending"])

    def test_no_independence_across_audiences(self):
        for name, rows in self.rows.items():
            self.rows[name] = rows[:7] if name == "left" else journal(case="thread")[name]
        for name in self.rows:
            self.assertFalse(self.read(self.open_book(name))["pending"])

    def test_session_does_not_survive_reopen_or_change_of_audience(self):
        book = self.open_book()
        approve, publish = self.commands(book)
        for reader in self.open_book(), self.open_book("right"):
            with self.assertRaises(ContractError):
                self.read(reader, command=approve)
        for bad in [dict(approve, reviewer="stranger"), dict(approve, review_session=None),
                    dict(approve, action="other")]:
            with self.assertRaises(ContractError):
                self.read(book, command=bad)
        with self.assertRaises(ContractError):
            self.read(book, command=publish)
        with self.assertRaises(ContractError):
            self.open_book("outsider")

    def test_missing_peer_retains_new_undo_and_clock(self):
        book = self.open_book()
        newer = revoked(self.rows, "left")
        with self.assertRaises(ContractError):
            self.read(book, {"left": newer["left"]}, now=NOW+1)
        for rows, now in [(self.rows, NOW+1), (newer, NOW)]:
            with self.assertRaises(ContractError):
                self.read(self.open_book(), rows, now=now)
        self.assertFalse(self.read(book, newer, now=NOW+1)["pending"])

    def test_expiry_seen_by_peer_survives_reopen(self):
        book = self.open_book()
        approve, publish = self.commands(book)
        self.read(book, command=approve)
        self.read(self.open_book("right"), now=30*DAY)
        with self.assertRaises(ContractError):
            self.read(book, command=publish)
        self.assertFalse(self.read(book, now=30*DAY)["pending"])

    def test_peer_progress_during_validation_prevents_publication(self):
        book, peer = self.open_book(), self.open_book("right")
        approve, publish = self.commands(book)
        self.read(book, command=approve)
        newer = revoked(self.rows, "right")
        validate = book._validate

        def advance(rows, now):
            validate(rows, now)
            self.read(peer, newer)

        with patch.object(book, "_validate", advance):
            with self.assertRaises(ContractError):
                self.read(book, command=publish)
        self.assertEqual(self.read(book, newer)["current"]["revision"], 1)
        self.assertEqual(self.read(book, newer, command=publish)["current"]["revision"], 2)

    def test_final_transaction_failure_stops_the_volatile_book(self):
        book = self.open_book()
        approve, publish = self.commands(book)
        self.read(book, command=approve)
        transaction = book._pin._transaction
        calls = 0

        @contextmanager
        def fail_on_exit():
            nonlocal calls
            calls += 1
            with transaction() as data:
                yield data
                if calls == 2:
                    raise ContractError("lost transaction")

        with patch.object(book._pin, "_transaction", fail_on_exit):
            with self.assertRaisesRegex(ContractError, "lost transaction"):
                self.read(book, command=publish)
        with self.assertRaisesRegex(ContractError, "recovery required"):
            self.read(book)
        self.assertEqual(self.read(self.open_book())["current"]["revision"], 1)

    def test_complete_redelivery_after_announced_suffix_is_required(self):
        book = self.open_book()
        current = revoked(self.rows, "right")
        with self.assertRaises(ContractError):
            self.read(book, through=counts(current))
        with self.assertRaises(ContractError):
            self.read(self.open_book())
        self.assertTrue(self.read(book, current)["pending"])

    def test_invalid_peer_annotation_cannot_be_replaced_on_reopen(self):
        changed = journal()
        changed["right"][4]["left"] = 1  # inside a surrogate pair
        with self.assertRaises(ContractError):
            self.read(self.open_book(), changed)
        with self.assertRaises(ContractError):
            self.read(self.open_book())

    def test_scalar_copies_outlive_caller_edits_during_validation(self):
        book = self.open_book()
        validate = book._validate

        def edit(rows, now):
            validate(rows, now)
            self.rows["left"][4]["occasion"] = "work"
            self.rows["right"].clear()

        with patch.object(book, "_validate", edit):
            self.assertEqual(len(self.read(book)["pending"]), 1)
        with self.assertRaises(ContractError):
            self.read(book)
        self.assertTrue(self.read(book, journal())["pending"])

    def test_wrong_creation_and_changed_roster_cannot_observe(self):
        from s90_lanes.evolution_group import GroupFeedbackEvolution
        wrong = GroupFeedbackEvolution(self.path, "other", **roster(), audience="left",
                                       reviewer=REVIEWER, initial_traits=BASE["initial_traits"])
        more = ("left", "right", "guest")
        for book in wrong, self.open_book(**roster(more)):
            with self.assertRaises(ContractError):
                self.read(book, journal(more), now=30*DAY)
        self.assertTrue(self.read(self.open_book())["pending"])
