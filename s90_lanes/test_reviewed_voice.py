"""Offline bridge from a pinned evolution to a separately approved voice."""
from hashlib import sha256
from unittest import TestCase

from scripts import replay_evolution27 as evo
from scripts import replay_personality98 as voice
from s90_integrated.schema import ContractError
from s90_lanes.reviewed_voice import ReviewedVoice, approval_digest

NOW = evo.NOW + 4
IDENTITY = dict(scope="private", agent="owner", audience="voice", edition="edition-2", revision=2)


def release():
    return dict(voice.publication(), **IDENTITY, at_utc=NOW-2, expires_utc=NOW+90)


def current(raw, publication):
    return sha256(raw).hexdigest(), approval_digest(raw, publication, occasion="daily")


def config(raw, publication, latest):
    return dict(checkpoint=raw, publication=publication, latest=latest, **evo.BOUND,
                occasion="daily", basis=voice.BASIS, now_utc=NOW,
                zone="UTC", tokenizer="test-codepoints", count_tokens=len, budget_tokens=1024)


def turn(seq=1, **fields):
    return voice.decision(seq, **dict(IDENTITY, at_utc=NOW+seq, expires_utc=NOW+15, **fields))


class ReviewedVoiceTests(TestCase):
    def setUp(self):
        self.book = evo.ledger()
        evo.cycle(self.book, evo.pair())
        self.raw = self.book.checkpoint()
        self.pub = release()
        self.pins = current(self.raw, self.pub)

    def open(self, **fields):
        return ReviewedVoice(**(config(self.raw, self.pub, lambda: self.pins) | fields))

    def test_same_request_and_local_adjustments_are_unchanged(self):
        guarded = self.open()
        original = voice.session(scope="private", agent="owner", audience="voice", publication=self.pub)
        msgs, rows, other_msgs, other_rows = [], [], [], []
        for index, options in enumerate(({}, {"length": "brief"}, {"occasion": "work"}, {}), 1):
            row = turn(index, **options)
            expected = voice.step(original, other_msgs, other_rows, row)
            actual = voice.step(guarded, msgs, rows, row)
            self.assertEqual(actual, expected)
            self.assertEqual(actual["selected"]["tone"], "plain" if index == 3 else "warm")
            self.assertEqual(actual["selected"]["length"], "brief" if index == 2 else "normal")
        self.assertEqual(self.book.checkpoint(), self.raw)

    def test_new_log_pin_alone_cannot_approve_a_different_source_set(self):
        alt = evo.ledger()
        evo.cycle(alt, [dict(r, source_id="other"+r["source_id"]) for r in evo.pair()])
        raw = alt.checkpoint()
        self.pins = (sha256(raw).hexdigest(), self.pins[1])
        with self.assertRaises(ContractError):
            self.open(checkpoint=raw)

    def test_even_a_repinned_catalog_cannot_revive_abandoned_edition(self):
        for action in ("withdraw", "rollback"):
            book = evo.restore(self.book, NOW)
            if action == "withdraw":
                book.withdraw("r1", reviewer="host", at_utc=NOW)
            else:
                book.rollback("edition-1", reviewer="host", at_utc=NOW)
            self.raw = book.checkpoint()
            self.pins = current(self.raw, self.pub)
            with self.subTest(action=action), self.assertRaises(ContractError):
                self.open()

    def test_same_revision_wrong_basis_or_occasion_default_is_rejected(self):
        for key in ("basis", "defaults", "before", "after"):
            p = release()
            if key == "basis":
                p["basis"] = "unapproved replacement"
            elif key == "defaults":
                for row in p["styles"]:
                    row["default"] = (row["tone"], row["length"]) == ("plain", "normal")
            elif key == "before":
                p["at_utc"] -= 1
            else:
                p["expires_utc"] = 10 * evo.DAY + 1
            self.pins = current(self.raw, p)
            with self.subTest(key=key), self.assertRaises(ContractError):
                self.open(publication=p)

    def test_canonical_encoding_cannot_hide_tuple_styles_or_modified_variant(self):
        p = release()
        p["styles"] = tuple(p["styles"])
        with self.assertRaises(ContractError):
            self.open(publication=p)
        self.pub["styles"][-1]["expression"] = "unapproved"
        with self.assertRaises(ContractError):
            self.open()

    def test_untrusted_catalog_is_snapshotted_before_requesting_latest(self):
        def observe():
            self.pub["styles"] = object()
            return self.pins

        protected = self.open(latest=observe)
        result = voice.step(protected, [], [], turn())
        self.assertEqual(result["selected"]["tone"], "warm")

    def test_one_tick_either_side_of_expiry_and_no_clock_rewind(self):
        self.pub["expires_utc"] = 10 * evo.DAY
        self.pins = current(self.raw, self.pub)
        live = self.open()
        row = turn()
        row.update(at_utc=10*evo.DAY-1, expires_utc=10*evo.DAY+10)
        msgs, decisions = [], []
        receipt = voice.step(live, msgs, decisions, row)["selected"]
        self.assertEqual(receipt["expires_utc"], 10*evo.DAY)
        for now in (10*evo.DAY, 10*evo.DAY-1):
            with self.assertRaises(ContractError):
                live.begin(msgs, decisions=decisions, through=1, now_utc=now, activities=[])

    def test_pending_candidate_and_mismatched_identity_are_not_publication(self):
        pending = evo.ledger()
        pending.propose(evo.pair(), audience="voice", now_utc=evo.NOW)
        for field in ("scope", "actor", "audience", "reviewer", "occasion"):
            with self.subTest(field=field), self.assertRaises(ContractError):
                self.open(**{field: "peer"})
        self.raw = pending.checkpoint()
        self.pins = current(self.raw, self.pub)
        with self.assertRaises(ContractError):
            self.open()

    def test_counting_race_blocks_delivery_and_old_pins_cannot_reopen(self):
        previous = self.pins

        def count(text):
            self.pins = (previous[0], "0"*64)
            return len(text)

        live = self.open(count_tokens=count)
        with self.assertRaisesRegex(ContractError, "stale voice"):
            voice.step(live, [], [], turn())
        self.pins = previous
        with self.assertRaisesRegex(ContractError, "closed voice"):
            voice.step(live, [], [], turn())

    def test_external_latest_failure_closes_live_object(self):
        available = True

        def read():
            if not available:
                raise OSError("latest unavailable")
            return self.pins

        live = self.open(latest=read)
        available = False
        with self.assertRaises(OSError):
            voice.step(live, [], [], turn())
        available = True
        with self.assertRaisesRegex(ContractError, "closed voice"):
            voice.step(live, [], [], turn())

    def test_withdrawal_observed_before_next_turn_stops_old_catalog(self):
        live = self.open()
        msgs, rows = [], []
        voice.step(live, msgs, rows, turn())
        self.book.withdraw("r1", reviewer="host", at_utc=NOW+2)
        self.pins = sha256(self.book.checkpoint()).hexdigest(), self.pins[1]
        with self.assertRaisesRegex(ContractError, "stale voice"):
            voice.step(live, msgs, rows, turn(2))

    def test_unknown_or_declined_approval_cannot_be_treated_as_success(self):
        for invalid in ([], None, "none", list(self.pins), (self.pins[0], None), self.pins[::-1]):
            with self.assertRaises(ContractError):
                self.open(latest=lambda: invalid)

    def test_new_approval_after_manual_rollback_accepts_only_the_new_edition(self):
        current_edition = self.book.rollback("edition-1", reviewer="host", at_utc=NOW)
        raw = self.book.checkpoint()
        fields = dict(edition=current_edition["edition"], revision=3)
        pub = dict(self.pub, **fields, at_utc=NOW)
        for item in pub["styles"]:
            item["default"] = (item["tone"], item["length"]) == ("plain", "normal")
        self.pins = current(raw, pub)
        with self.assertRaises(ContractError):
            voice.step(self.open(checkpoint=raw, publication=pub), [], [], turn())
        guarded = self.open(checkpoint=raw, publication=pub)
        selected = voice.step(guarded, [], [], turn(**fields))["selected"]
        self.assertEqual((selected["revision"], selected["tone"]), (3, "plain"))

    def test_two_axes_preserve_parent_expiry_even_if_child_lives_longer(self):
        evo.cycle(self.book, [dict(r, expires_utc=evo.DAY*11) for r in evo.pair("length")],
                  at=evo.NOW+2)
        raw = self.book.checkpoint()
        pub = dict(self.pub, edition="edition-3", revision=3, at_utc=NOW, expires_utc=evo.DAY*10+1)
        for item in pub["styles"]:
            if item["occasion"] == "daily":
                item["default"] = item["tone"] == "warm" and item["length"] == "brief"
        self.pins = current(raw, pub)
        with self.assertRaisesRegex(ContractError, "support expires"):
            self.open(checkpoint=raw, publication=pub)
        pub["expires_utc"] -= 1
        self.pins = current(raw, pub)
        live = self.open(checkpoint=raw, publication=pub)
        result = voice.step(live, [], [], turn(edition="edition-3", revision=3))
        self.assertEqual(result["selected"]["length"], "brief")
