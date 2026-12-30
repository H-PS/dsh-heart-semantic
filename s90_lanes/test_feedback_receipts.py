"""Explicit delivery reconciliation, independent of the paired replay generator."""
from hashlib import sha256
from unittest import TestCase

from scripts.replay_feedback102 import (SESSION, claim, comment, delivery, dialogue, effect,
                                        event, message, record, withdrawal)
from s90_integrated.schema import ContractError
from s90_lanes.feedback import FeedbackSession


def project(rows, live=None):
    return (live or FeedbackSession(**SESSION)).project(rows, through=len(rows), now_utc=30)


def resolve(unknown, stage, **fields):
    seq = unknown["seq"] + 1
    row = dict(unknown, action="reconcile", seq=seq, at_utc=seq, previous=seq-1,
               evidence=f"observed-{seq}", unknown_evidence=unknown["evidence"], resolved=stage)
    return dict(row, **fields)


class FeedbackReceipts(TestCase):
    def test_each_gap_needs_its_own_attestation_before_display(self):
        rows = dialogue()[:2]
        session = FeedbackSession(**SESSION)
        for receipt in dialogue()[2:5]:
            i = len(rows) + 1
            unknown = dict(receipt, action="unknown", seq=i, at_utc=i, previous=i-1)
            rows.append(unknown)
            self.assertEqual(project(rows, session)["deliveries"][0]["status"], "unknown")
            raw = session.checkpoint()
            rows.append(resolve(unknown, receipt["action"]))
            restored = FeedbackSession.restore(raw, expected_sha256=sha256(raw).hexdigest(), **SESSION,
                                               records=rows, through=i+1, now_utc=30)
            actual = project(rows, session)
            self.assertEqual(actual, project(rows, restored))
            self.assertEqual(actual["deliveries"][0]["status"], receipt["action"])
        rows.extend([comment(9), claim(10, display=8)])
        result = project(rows, session)
        self.assertEqual(result["deliveries"][0]["receipts"], list(range(2, 9)))
        self.assertEqual(result["deliveries"][0]["at_utc"], 8)
        self.assertEqual([f["display"] for f in result["feedback"]], [8])

    def test_wrong_unknown_evidence_cannot_settle_display(self):
        rows = dialogue()[:4] + [dict(dialogue()[4], action="unknown")]
        good = resolve(rows[-1], "displayed")
        self.assertEqual(project(rows+[good])["deliveries"][0]["status"], "displayed")
        for patch in (dict(unknown_evidence="unrelated"), dict(evidence=rows[-1]["evidence"]),
                      dict(unknown_evidence=rows[3]["evidence"]), dict(previous=4), dict(id="wrong"),
                      dict(version=2), dict(digest="changed"), dict(target=2), dict(at_utc=4),
                      dict(resolved="unknown"), dict(resolved="generated"), dict(resolved="delivered"),
                      dict(resolved="submitted"), dict(resolved="invalidated"), dict(resolved=True)):
            with self.subTest(patch=patch), self.assertRaises(ContractError):
                project(rows+[dict(good, **patch)])

    def test_unknown_is_neither_success_nor_retry(self):
        for gap in (3, 4, 5):
            base = dialogue()
            unknown = dict(base[gap-1], action="unknown")
            prefix = base[:gap-1] + [unknown]
            next_stage = base[gap-1]["action"]
            for action in ("submitted", "delivered", "displayed", "failed", "unknown"):
                direct = dict(unknown, seq=gap+1, at_utc=gap+1, previous=gap, evidence="late", action=action)
                with self.subTest(gap=gap, action=action), self.assertRaises(ContractError):
                    project(prefix + [direct])
            failed = resolve(unknown, "failed")
            self.assertEqual(project(prefix+[failed])["deliveries"][0]["status"], "failed")
            for terminal in (dict(unknown, action="failed"), failed, resolve(unknown, next_stage)):
                history = prefix[:terminal["seq"]-1] + [terminal]
                with self.assertRaises(ContractError):
                    project(history + [resolve(terminal, next_stage)])
            for wrong in {"submitted", "delivered", "displayed"} - {next_stage}:
                with self.assertRaises(ContractError):
                    project(prefix+[resolve(unknown, wrong)])

    def test_comment_before_late_display_never_binds(self):
        rows = dialogue()[:4] + [dict(dialogue()[4], action="unknown")]
        late = resolve(rows[-1], "displayed", seq=7, at_utc=7)
        rows += [comment(6), late]
        with self.assertRaises(ContractError):
            project(rows + [claim(8, source=6, display=7)])
        with self.assertRaises(ContractError):
            project(rows + [claim(8, source=6, display=5)])
        visible = project(rows + [comment(8), claim(9, display=7)])
        self.assertEqual([c["claim"] for c in visible["feedback"]], [9])

    def test_invalidating_either_receipt_removes_binding_and_blocks_reuse(self):
        rows = dialogue()[:4] + [dict(dialogue()[4], action="unknown")]
        late = resolve(rows[-1], "displayed")
        invalidate = record(6, "invalidate", receipt=5, evidence="invalid")
        with self.assertRaises(ContractError):
            project(rows+[invalidate, dict(late, seq=7, at_utc=7)])
        rows += [late, comment(7), claim(8, display=6)]
        self.assertEqual(len(project(rows)["feedback"]), 1)
        for i in range(2, 7):
            result = project(rows + [dict(invalidate, seq=9, at_utc=9, receipt=i)])
            self.assertEqual(result["feedback"], [])
            delivery_row, = result["deliveries"]
            self.assertEqual(delivery_row["status"], "invalidated")
            self.assertEqual(delivery_row["receipts"], [])
            self.assertIsNone(delivery_row["at_utc"])
        self.assertFalse(project(rows+[withdrawal(9, rows[0])])["deliveries"])

    def test_exact_effect_chain_and_later_normal_receipts(self):
        rows = dialogue(True)
        unknown = dict(rows[7], action="unknown")
        fixed = rows[:7] + [unknown, resolve(unknown, "submitted")]
        fixed += [dict(item, seq=i, at_utc=i, previous=i-1) for i, item in enumerate(rows[8:10], 10)]
        fixed += [comment(12, 6), claim(13, 6, about="effect", display=11)]
        self.assertEqual(project(fixed)["feedback"][0]["effect"]["proof"], 5)
        unknown_effect = fixed.copy()
        unknown_effect[4] = dict(rows[4], outcome="unknown")
        self.assertFalse(project(unknown_effect)["feedback"])
        fixed.append(effect(14, event(6, "withdraw", source=5, at_utc=14)))
        self.assertFalse(project(fixed)["feedback"])

    def test_parallel_replies_cannot_swap_gap_receipts(self):
        a = dialogue()[:4] + [dict(dialogue()[4], action="unknown")]
        b = message(6, "b")
        rows = a + [b] + delivery(b)
        rows[-1] = dict(rows[-1], action="unknown")
        first = resolve(a[-1], "displayed", seq=11, at_utc=11)
        second = resolve(rows[-1], "displayed", seq=12, at_utc=12)
        for patch in (dict(unknown_evidence=second["unknown_evidence"]), dict(previous=10),
                      dict(target=6, id="b")):
            with self.assertRaises(ContractError):
                project(rows+[dict(first, **patch)])
        self.assertEqual([d["status"] for d in project(rows+[first, second])["deliveries"]],
                         ["displayed", "displayed"])
