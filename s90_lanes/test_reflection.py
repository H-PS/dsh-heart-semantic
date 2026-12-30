"""Reflection is an evidence-bound, read-only consumer."""
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.reflection import ReflectionSession


BINDING = dict(stream="reflection", scope="thread", agent="voice", audience="owner")


def record(seq, action, **fields):
    return dict(BINDING, seq=seq, at_utc=seq, action=action, **fields)


def evidence(seq, kind, state, digest, **fields):
    return record(seq, "evidence", kind=kind, state=state, digest=digest, **fields)


def candidate(seq, name, error_type, subject, source, polarity="supports"):
    return record(seq, "candidate", candidate=name, error_type=error_type,
                  subject=subject, evidence=source, polarity=polarity)


def view(rows, now=30, session=None, through=None):
    return (session or ReflectionSession(**BINDING)).project(
        rows, through=len(rows) if through is None else through, now_utc=now)


class ReflectionTests(TestCase):
    def test_statuses_are_explicit_and_evidence_is_deduplicated(self):
        rows = [
            evidence(1, "receipt", "confirmed", "r1"),
            candidate(2, "c1", "execution", "op-1", 1),
            evidence(3, "receipt", "unknown", "r2"),
            candidate(4, "c2", "timing", "op-2", 3),
            evidence(5, "message", "missing", "m1"),
            candidate(6, "c3", "listening", "msg-1", 5),
            evidence(7, "feedback", "confirmed", "f1"),
            candidate(8, "c4", "expression", "reply-1", 7, "contradicts"),
            evidence(9, "feedback", "confirmed", "f2"),
            candidate(10, "c4", "expression", "reply-1", 9),
            evidence(11, "receipt", "confirmed", "r1"),
            candidate(12, "c1", "execution", "op-1", 11),
        ]
        packet = view(rows)
        by_name = {item["candidate"]: item for item in packet["candidates"]}
        self.assertEqual(by_name["c1"]["status"], "supported")
        self.assertEqual(list(by_name["c1"]["evidence"]), ["r1"])
        self.assertEqual(by_name["c2"]["status"], "unknown")
        self.assertEqual(by_name["c3"]["status"], "missing")
        self.assertEqual(by_name["c4"]["status"], "disputed")
        self.assertEqual(list(packet["disputed"]), ["c4"])
        self.assertNotIn("personality", packet)
        self.assertNotIn("experiences", packet)

    def test_withdrawal_propagates_to_dependents(self):
        rows = [evidence(1, "receipt", "confirmed", "r1"),
                candidate(2, "c1", "execution", "op-1", 1),
                evidence(3, "receipt", "confirmed", "r1"),
                candidate(4, "c1", "execution", "op-1", 3),
                record(5, "withdraw", source=1)]
        self.assertFalse(view(rows)["candidates"])
        rows.append(record(6, "withdraw", source=2))
        self.assertFalse(view(rows)["candidates"])

    def test_parent_evidence_is_transitive(self):
        rows = [evidence(1, "message", "confirmed", "root"),
                evidence(2, "receipt", "confirmed", "child", parent=1),
                candidate(3, "c1", "execution", "op-1", 2)]
        self.assertEqual(view(rows)["candidates"][0]["status"], "supported")
        self.assertFalse(view(rows + [record(4, "withdraw", source=1)])["candidates"])
        with self.assertRaises(ContractError):
            view([evidence(1, "receipt", "confirmed", "r1"),
                  evidence(2, "receipt", "confirmed", "r2", parent=9)])

    def test_candidate_cannot_use_withdrawn_or_future_evidence(self):
        rows = [evidence(1, "receipt", "confirmed", "r1"), record(2, "withdraw", source=1)]
        with self.assertRaises(ContractError):
            view(rows + [candidate(3, "c1", "execution", "op-1", 1)])
        with self.assertRaises(ContractError):
            view([candidate(1, "c1", "execution", "op-1", 2)])

    def test_prefix_is_monotonic_and_rewrite_is_rejected(self):
        rows = [evidence(1, "receipt", "unknown", "r1"),
                candidate(2, "c1", "execution", "op-1", 1)]
        session = ReflectionSession(**BINDING)
        first = view(rows, session=session)
        self.assertEqual(first, view(rows, session=session))
        with self.assertRaises(ContractError):
            view(rows, now=29, session=session)
        with self.assertRaises(ContractError):
            view([rows[0], dict(rows[1], subject="changed")], session=session)
        with self.assertRaises(ContractError):
            view(rows[:1], session=ReflectionSession(**BINDING), through=2)

    def test_invalid_type_and_duplicate_candidate_are_rejected(self):
        rows = [evidence(1, "receipt", "confirmed", "r1"),
                candidate(2, "c1", "execution", "op-1", 1)]
        with self.assertRaises(ContractError):
            view(rows + [candidate(3, "c1", "execution", "op-1", 1)])
        with self.assertRaises(ContractError):
            view([dict(rows[0], state=True)])
        with self.assertRaises(ContractError):
            view([dict(rows[0], kind="other")])

    def test_duplicate_digest_cannot_shed_or_change_provenance(self):
        rows = [evidence(1, "receipt", "confirmed", "root"),
                evidence(2, "effect", "confirmed", "derived", parent=1),
                evidence(3, "receipt", "confirmed", "other")]
        for copy in (evidence(4, "effect", "confirmed", "derived"),
                     evidence(4, "effect", "confirmed", "derived", parent=3),
                     evidence(4, "effect", "unknown", "derived", parent=1),
                     evidence(4, "receipt", "confirmed", "derived", parent=1)):
            with self.subTest(copy=copy), self.assertRaises(ContractError):
                view(rows + [copy])
        rows += [evidence(4, "receipt", "confirmed", "root"),
                 evidence(5, "effect", "confirmed", "derived", parent=4),
                 candidate(6, "a", "execution", "one", 2),
                 candidate(7, "a", "execution", "one", 5),
                 candidate(8, "b", "execution", "two", 3)]
        self.assertEqual(len(view(rows)["candidates"]), 2)
        rows.append(record(9, "withdraw", source=1))
        self.assertEqual([c["candidate"] for c in view(rows)["candidates"]], ["b"])

    def test_ancestor_uncertainty_is_transitive_and_local(self):
        for state in ("missing", "unknown", "confirmed"):
            rows = [evidence(1, "receipt", state, "parent"),
                    evidence(2, "effect", "confirmed", "child", parent=1),
                    evidence(3, "display", "confirmed", "leaf", parent=2),
                    candidate(4, "a", "execution", "one", 3)]
            item, = view(rows)["candidates"]
            self.assertEqual(item["status"], "supported" if state == "confirmed" else state)
            rows.extend([evidence(5, "receipt", "confirmed", "other"),
                         candidate(6, "a", "execution", "one", 5, "contradicts")])
            item, = view(rows)["candidates"]
            self.assertEqual(item["status"], "disputed" if state == "confirmed" else "rejected")

    def test_undo_retires_same_claim_through_digest_aliases_only(self):
        rows = [evidence(1, "feedback", "confirmed", "one"),
                evidence(2, "feedback", "confirmed", "one"),
                candidate(3, "x", "expression", "reply", 1),
                candidate(4, "x", "expression", "reply", 2),
                candidate(5, "y", "expression", "reply", 2),
                record(6, "withdraw", source=3)]
        self.assertEqual([item["candidate"] for item in view(rows)["candidates"]], ["y"])
        with self.assertRaises(ContractError):
            view(rows + [evidence(7, "feedback", "confirmed", "one"),
                         candidate(8, "x", "expression", "reply", 7)])
        rows.extend([evidence(7, "feedback", "confirmed", "two"),
                     candidate(8, "x", "expression", "reply", 7)])
        self.assertEqual(view(rows)["candidates"][0]["evidence"], ["two"])
