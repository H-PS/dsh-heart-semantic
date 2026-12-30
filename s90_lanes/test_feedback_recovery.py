"""Local single-writer recovery. The host's latest pin is a separate input."""
from hashlib import sha256
import json
from unittest import TestCase

from scripts.replay_feedback102 import (BINDING, SESSION, claim, comment, dialogue, effect,
                                        event, message, record, withdrawal)
from s90_integrated.schema import ContractError
from s90_lanes.feedback import FeedbackSession


def read(session, rows, now=30):
    return session.project(rows, through=len(rows), now_utc=now)


def save(rows, now=30):
    session = FeedbackSession(**SESSION)
    read(session, rows, now)
    return session.checkpoint()


def restore(raw, rows, now=30, **changes):
    options = dict(SESSION, records=rows, through=len(rows), now_utc=now,
                   expected_sha256=sha256(raw).hexdigest())
    return FeedbackSession.restore(raw, **dict(options, **changes))


class FeedbackRecovery(TestCase):
    def test_restore_and_project_replays_once_including_latest_control(self):
        class Metered(FeedbackSession):
            calls = 0

            def project(self, *args, **kwargs):
                self.calls += 1
                return super().project(*args, **kwargs)

        rows = dialogue(True)
        raw = save(rows)
        tail = rows + [effect(13, event(6, "withdraw", source=5, at_utc=13))]
        options = dict(SESSION, expected_sha256=sha256(raw).hexdigest(),
                       records=tail, through=len(tail), now_utc=30)
        session, packet = Metered.restore_and_project(raw, **options)
        self.assertEqual(session.calls, 1)
        self.assertEqual(session.checkpoint(), save(tail))
        self.assertEqual(packet, read(FeedbackSession(**SESSION), tail))
        self.assertFalse(packet["feedback"])
        with self.assertRaises(TypeError):
            packet["deliveries"].clear()
        for patch in (dict(expected_sha256="0"*64), dict(records=rows),
                      dict(records=rows+[dict(tail[-1], self_seq=8)]), dict(now_utc=29)):
            with self.assertRaises(ContractError):
                Metered.restore_and_project(raw, **dict(options, **patch))

    def test_same_length_undo_substitution_rejected_on_restart(self):
        rows = dialogue()
        original = rows + [record(8, "undo", actor="owner", claim=7)]
        replacement = rows + [message(8, "unrelated")]
        self.assertFalse(read(FeedbackSession(**SESSION), original)["feedback"])
        self.assertTrue(read(FeedbackSession(**SESSION), replacement)["feedback"])
        raw = save(original)
        with self.assertRaises(ContractError):
            restore(raw, replacement)
        with self.assertRaises(ContractError):
            restore(raw, rows)
        restored = restore(raw, original)
        self.assertFalse(read(restored, original)["feedback"])
        with self.assertRaises(ContractError):
            read(restored, rows)

    def test_valid_suffix_must_be_replayed_before_resume(self):
        rows = dialogue(True)
        raw = save(rows)
        for tail in (record(13, "invalidate", receipt=8, evidence="withdrawn"),
                     withdrawal(13, rows[10]), withdrawal(13, rows[5]),
                     effect(13, event(6, "withdraw", source=5, at_utc=13))):
            with self.subTest(tail=tail["action"]):
                extended = rows + [tail]
                session = restore(raw, extended)
                self.assertEqual(session.checkpoint(), save(extended))
                with self.assertRaises(ContractError):
                    read(session, rows)
                self.assertFalse(read(session, extended)["feedback"])
        with self.assertRaises(ContractError):
            restore(raw, rows, through=13)
        with self.assertRaises(ContractError):
            restore(raw, rows + [record(13, "undo", actor="other", claim=12)])

    def test_every_prefix_and_position_survive_disputes(self):
        rows = dialogue() + [comment(8), claim(9), comment(10), claim(11, start=5, end=7)]
        live = FeedbackSession(**SESSION)
        for n in range(len(rows)+1):
            prefix = rows[:n]
            packet = read(live, prefix)
            raw = live.checkpoint()
            session = restore(raw, prefix)
            self.assertEqual(read(session, prefix), packet)
            self.assertEqual(session.checkpoint(), raw)
        self.assertEqual(packet["disputed"], [7, 9])
        self.assertEqual(packet["feedback"][0]["target"]["span_utf16"], [5, 7])

    def test_checkpoint_omits_private_data_and_uses_frozen_inputs(self):
        rows = dialogue(True)
        session = FeedbackSession(**SESSION)
        read(session, rows)
        rows[-1]["assessment"] = "reject"
        raw = session.checkpoint()
        self.assertEqual(raw, save(dialogue(True)))
        self.assertEqual(set(json.loads(raw)), {"schema", "through", "as_of_utc", "prefix_sha256"})
        for value in ("小花", "effect1", "delivery-7", BINDING["provider"], SESSION["stream"]):
            self.assertNotIn(value, raw.decode())
        with self.assertRaises(ContractError):
            restore(raw, rows)
        reordered = [dict(reversed(list(row.items()))) for row in dialogue(True)]
        self.assertEqual(restore(raw, reordered).checkpoint(), raw)

    def test_empty_checkpoint_binds_scope_and_effect_even_without_rows(self):
        raw = save([])
        for patch in (dict(audience="new"), dict(scope="new"), dict(agent="new"),
                      dict(stream="new"), dict(effect_binding=None),
                      dict(effect_binding=dict(BINDING, target="new")),
                      dict(effect_binding=dict(BINDING, stream="new"))):
            with self.subTest(patch=patch), self.assertRaises(ContractError):
                restore(raw, [], **patch)
        self.assertEqual(restore(raw, dialogue()).checkpoint(), save(dialogue()))

    def test_later_expiry_cannot_be_rewound_or_ignored(self):
        rows = dialogue()
        raw = save(rows)
        restored = restore(raw, rows, now=450)
        self.assertFalse(read(restored, rows, 450)["feedback"])
        expired = restored.checkpoint()
        self.assertEqual(expired, save(rows, 450))
        with self.assertRaises(ContractError):
            restore(expired, rows, now=449)
        with self.assertRaises(ContractError):
            restore(raw, rows, now=450, expected_sha256=sha256(expired).hexdigest())

    def test_stale_batch_does_not_discard_trusted_expiry_clock(self):
        rows = dialogue()
        for through in (6, True, "7", 7):
            with self.subTest(through=through):
                live = restore(save(rows), rows)
                with self.assertRaises(ContractError):
                    live.project(rows[:-1], through=through, now_utc=450)
                with self.assertRaises(ContractError):
                    live.checkpoint()
                with self.assertRaises(ContractError):
                    read(live, rows, 449)
                self.assertFalse(read(live, rows, 450)["feedback"])
                self.assertEqual(live.checkpoint(), save(rows, 450))

    def test_invalid_clock_cannot_hide_a_low_watermark_control(self):
        rows = dialogue()
        live = restore(save(rows), rows)
        with self.assertRaises(ContractError):
            live.project(rows+[record(8, "undo", actor="owner", claim=7)], through=6, now_utc=None)
        with self.assertRaises(ContractError):
            read(live, rows)

    def test_only_a_successful_complete_delivery_can_be_exported(self):
        rows = dialogue()
        live = FeedbackSession(**SESSION)
        with self.assertRaises(ContractError):
            live.checkpoint()
        read(live, rows)
        with self.assertRaises(ContractError):
            live.project(rows, through=8, now_utc=30)
        with self.assertRaises(ContractError):
            live.checkpoint()
        extended = rows + [record(8, "undo", actor="owner", claim=7)]
        read(live, extended)
        self.assertEqual(live.checkpoint(), save(extended))
        with self.assertRaises(ContractError):
            read(live, extended + [None])
        with self.assertRaises(ContractError):
            live.checkpoint()

    def test_even_pinned_noncanonical_or_impossible_state_is_rejected(self):
        rows = dialogue()
        raw = save(rows)
        for bad in (b"", b"null", b"{", raw+b" ", raw.replace(b"{", b'{"through":7,', 1),
                    b"[]" * 800, b"[" * 1100 + b"]" * 1100):
            with self.assertRaises(ContractError):
                restore(bad, rows)
        for patch in (dict(through=True), dict(through=8), dict(through=-1), dict(as_of_utc=6),
                      dict(as_of_utc=30.0), dict(schema="other"), dict(extra="no")):
            bad = json.dumps(dict(json.loads(raw), **patch), sort_keys=True, separators=(",", ":")).encode()
            with self.subTest(patch=patch), self.assertRaises(ContractError):
                restore(bad, rows)
