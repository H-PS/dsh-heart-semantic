import json
from unittest import TestCase
from unittest.mock import Mock

from s90_integrated.schema import ContractError
from s90_lanes.personality import _encode
from s90_lanes.personality_epoch import pin
from s90_lanes.preference_recovery import checkpoint, restore
from s90_lanes.test_personality_preference import approved, guarded, message, prime, project
from scripts.replay_personality98 import BINDING, decision


class RecoveryTests(TestCase):
    def setUp(self):
        source = message(1, long_term_intent=True)
        review = decision(2, "review", length="brief")
        self.old = approved(source, review)
        self.latest = Mock(return_value=self.old)
        self.live = guarded(self.latest)
        self.messages, self.rows = prime(self.live, source, review, decision(3))
        self.args = dict(BINDING, **self.live._live._settings, count_tokens=len, latest=self.latest,
                         messages=self.messages, activities=[], decisions=self.rows, through=3, now_utc=3,
                         source_epoch=8)

    def reconnect(self, raw, **changes):
        options = dict(self.args, read_head=lambda: (8, pin(raw, epoch=8)))
        return restore(raw, **dict(options, **changes))

    def late_refusal(self, final):
        self.latest.side_effect = [self.old, final]
        with self.assertRaisesRegex(ContractError, "approval"):
            project(self.live, self.messages, self.rows)
        self.latest.side_effect = None
        return checkpoint(self.live)

    def next_turn(self, live, **fields):
        return project(live, self.messages + [message(4)], self.rows + [decision(4, **fields)])

    def assert_retained(self, final):
        raw = self.late_refusal(final)
        copy = self.reconnect(raw)
        with self.assertRaisesRegex(ContractError, "stale preference approval"):
            self.next_turn(copy)
        work = self.next_turn(self.reconnect(raw), occasion="work")
        self.assertEqual(work["selected"]["sources"]["length"], "edition")

    def test_late_denial_survives_reconnection(self):
        self.assert_retained(None)

    def test_late_revision_survives_reconnection(self):
        self.assert_retained(self.old._replace(revision=2))

    def test_reconnect_reads_no_approval_and_new_turn_still_needs_both_reads(self):
        self.assertIsNotNone(project(self.live, self.messages, self.rows))
        self.latest.reset_mock()
        copy = self.reconnect(checkpoint(self.live))
        self.latest.assert_not_called()
        self.assertIsNone(project(copy, self.messages, self.rows))
        self.latest.reset_mock()
        self.assertEqual(self.next_turn(copy), self.next_turn(self.live))
        self.assertEqual(self.latest.call_count, 4)

    def test_head_and_journal_must_remain_current_throughout_recovery(self):
        raw = self.late_refusal(None)
        head = 8, pin(raw, epoch=8)
        for bad in ((9, head[1]), (7, head[1]), (8, "old"), (True, head[1]), None):
            for replies in ([head, bad], [bad, head]):
                with self.subTest(position=replies.index(bad)):
                    with self.assertRaises(ContractError):
                        self.reconnect(raw, read_head=Mock(side_effect=replies))

        def mutate():
            self.messages[0]["text"] = "临时替换。"
            return head

        with self.assertRaises(ContractError):
            self.reconnect(raw, read_head=mutate)

    def test_old_pin_cannot_authorize_stripped_watermark(self):
        raw = self.late_refusal(None)
        data = json.loads(raw)
        data["observed"] = []
        with self.assertRaises(ContractError):
            self.reconnect(_encode(data), read_head=lambda: (8, pin(raw, epoch=8)))

    def test_invalid_approval_shape_rejected_even_with_matching_digest(self):
        raw = self.late_refusal(self.old._replace(revision=2))
        stamp = [2, 1, self.old.digest.hex()]
        for bad in ([[2, stamp], [2, None]], [[3, stamp]], [[True, None]], [[2.0, None]],
                    [[2, [True, 1, stamp[2]]]], [[2, [2, 2, stamp[2]]]], [[2, [2, 1, "ab"]]],
                    [[2, [2, 1, stamp[2].upper()]]], [[2]], {}, None):
            with self.subTest(index=type(bad).__name__):
                altered = _encode(dict(json.loads(raw), observed=bad))
                with self.assertRaises(ContractError):
                    self.reconnect(altered)

    def test_noncanonical_or_prior_unwrapped_snapshot_cannot_be_used(self):
        raw = self.late_refusal(None)
        for bad in (raw + b" ", self.live._live.checkpoint(), b"{}", b"null"):
            with self.assertRaises(ContractError):
                self.reconnect(bad)

    def test_denied_first_review_does_not_block_a_later_work_handoff(self):
        live = guarded(lambda _: None)
        rows = [decision(1, "review", length="brief")]
        self.assertIsNone(project(live, [], rows))
        rows.append(decision(2))
        messages = [message(2)]
        with self.assertRaisesRegex(ContractError, "missing or invalid"):
            project(live, messages, rows)
        with self.assertRaisesRegex(ContractError, "incomplete personality"):
            checkpoint(live)
        rows.append(decision(3, occasion="work"))
        messages.append(message(3))
        self.assertIsNotNone(project(live, messages, rows))
        raw = checkpoint(live)
        restored = self.reconnect(raw, messages=messages, decisions=rows)
        self.assertIsNone(project(restored, messages, rows))
        self.assertEqual(json.loads(checkpoint(restored))["observed"], [[1, None]])

    def test_checkpoint_is_not_available_inside_approval_read(self):
        def latest(seq):
            with self.assertRaisesRegex(ContractError, "serialize"):
                checkpoint(self.live)
            return self.old

        self.latest.side_effect = latest
        self.assertIsNotNone(project(self.live, self.messages, self.rows))
        self.assertIsNotNone(self.reconnect(checkpoint(self.live)))

    def test_bound_journals_and_clocks_rechecked(self):
        raw = self.late_refusal(None)
        for changes in (dict(through=2), dict(now_utc=2), dict(audience="different"),
                        dict(decisions=self.rows[:-1] + [decision(3, tone="plain")]),
                        dict(messages=[dict(self.messages[0], text="别的原话。"), self.messages[-1]])):
            with self.subTest(fields=list(changes)):
                with self.assertRaises(ContractError):
                    self.reconnect(raw, **changes)

    def test_reconnected_session_still_detects_a_late_withdrawal(self):
        self.assertIsNotNone(project(self.live, self.messages, self.rows))
        copy = self.reconnect(checkpoint(self.live))
        self.latest.side_effect = [self.old, None]
        with self.assertRaisesRegex(ContractError, "missing or invalid"):
            self.next_turn(copy)
        second = self.reconnect(checkpoint(copy), messages=self.messages + [message(4)],
                                decisions=self.rows + [decision(4)], through=4, now_utc=4)
        self.latest.side_effect = None
        with self.assertRaisesRegex(ContractError, "stale preference approval"):
            project(second, self.messages + [message(4), message(5)], self.rows + [decision(4), decision(5)])

    def test_unserializable_revision_prevents_publication(self):
        import sys
        limit = sys.get_int_max_str_digits()
        if limit:
            self.latest.return_value = self.old._replace(revision=10 ** limit)
            self.assertIsNotNone(project(self.live, self.messages, self.rows))
            with self.assertRaisesRegex(ContractError, "invalid preference checkpoint"):
                checkpoint(self.live)

    def test_restore_does_not_renew_an_expired_original_source(self):
        from time import monotonic
        from unittest.mock import patch

        self.messages[0]["expires_at"] = monotonic() + 600
        self.latest.return_value = approved(self.messages[0], self.rows[1])
        live = guarded(self.latest)
        prime(live, self.messages[0], self.rows[1], self.rows[2])
        self.assertIsNotNone(project(live, self.messages, self.rows))
        copy = self.reconnect(checkpoint(live))
        with patch("s90_lanes.personality_preference.monotonic", return_value=self.messages[0]["expires_at"]):
            with self.assertRaisesRegex(ContractError, "expired preference source"):
                self.next_turn(copy)

    def test_journal_change_during_final_head_read_is_detected(self):
        raw = self.late_refusal(None)
        head = 8, pin(raw, epoch=8)
        calls = []

        def head_reader():
            if calls:
                self.rows[0]["version"] = True
            calls.append(1)
            return head

        with self.assertRaisesRegex(ContractError, "changed preference journals"):
            self.reconnect(raw, read_head=head_reader)
        self.assertEqual(len(calls), 2)
