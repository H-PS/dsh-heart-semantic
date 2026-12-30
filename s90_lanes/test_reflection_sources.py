"""Independent roots must distinguish competing explanations of one observation."""
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.reflection import ReflectionSession
from s90_lanes.test_reflection import BINDING, candidate, evidence, record, view


def competing():
    return [evidence(1, "receipt", "confirmed", "shared"),
            evidence(2, "display", "confirmed", "shown", parent=1),
            evidence(3, "feedback", "confirmed", "comment", parent=2),
            candidate(4, "x", "expression", "reply", 3),
            candidate(5, "y", "timing", "reply", 1)]


def states(rows, **kwargs):
    return {c["candidate"]: c["status"] for c in view(rows, **kwargs)["candidates"]}


class ReflectionSources(TestCase):
    def test_expired_ancestor_removes_only_its_branch(self):
        for index in range(3):
            with self.subTest(index=index):
                rows = competing()[:4]+[evidence(5, "message", "confirmed", "separate"),
                                        candidate(6, "x", "expression", "reply", 5)]
                rows[index] = dict(rows[index], expires_utc=9)
                if index < 2:
                    rows[2] = dict(rows[2], expires_utc=11)
                live = ReflectionSession(**BINDING)
                first, = view(rows, now=8, session=live)["candidates"]
                self.assertEqual(first["roots"], ["shared", "separate"])
                last, = view(rows, now=9, session=live)["candidates"]
                self.assertEqual(last["roots"], ["separate"])
                self.assertEqual(last["source_sequences"], [6])
                self.assertEqual(last["status"], "supported")
                with self.assertRaises(ContractError):
                    view(rows, now=8, session=live)

    def test_expired_unique_support_returns_to_ambiguity(self):
        rows = competing()+[evidence(6, "schedule", "confirmed", "times", expires_utc=10),
                            candidate(7, "y", "timing", "reply", 6)]
        self.assertEqual(states(rows, now=9), {"x": "ambiguous", "y": "supported"})
        self.assertEqual(states(rows, now=10), {"x": "ambiguous", "y": "ambiguous"})

    def test_already_expired_support_cannot_conflict_or_be_referenced(self):
        rows = competing()
        rows[1] = dict(rows[1], expires_utc=5)
        self.assertEqual(states(rows), {"y": "supported"})
        with self.assertRaises(ContractError):
            view(rows+[candidate(6, "late", "timing", "reply", 3)])
        rows[1]["expires_utc"] = 6
        self.assertEqual(states(rows), {"y": "ambiguous"})

    def test_alias_cannot_change_expiry_or_bypass_the_read_clock(self):
        first = evidence(1, "receipt", "confirmed", "r", expires_utc=8)
        rows = [first, candidate(2, "x", "execution", "one", 1)]
        live = ReflectionSession(**BINDING)
        self.assertEqual(states(rows, now=7, session=live), {"x": "supported"})
        with self.assertRaises(ContractError):
            view(rows[:1], now=8, session=live)
        with self.assertRaises(ContractError):
            view(rows, now=7, session=live)
        self.assertFalse(states(rows, now=8, session=live))
        for options in ({}, {"expires_utc": 9}, {"expires_utc": 7}):
            with self.assertRaises(ContractError):
                view(rows+[evidence(3, "receipt", "confirmed", "r", **options)])
        for invalid in (True, 1, -1, 8.0, None):
            with self.assertRaises(ContractError):
                view([dict(first, expires_utc=invalid)])

    def test_shared_receipt_cannot_locate_two_different_errors(self):
        rows = competing()
        self.assertEqual(states(rows[:4]), {"x": "supported"})
        self.assertEqual(states(rows), {"x": "ambiguous", "y": "ambiguous"})
        packet = view(rows)
        self.assertEqual(packet["ambiguous"], ["x", "y"])
        self.assertEqual(packet["disputed"], [])
        self.assertEqual([c["roots"] for c in packet["candidates"]], [["shared"], ["shared"]])
        self.assertEqual(packet["candidates"][0]["evidence"], ["comment"])
        self.assertNotIn("experiences", packet)
        self.assertNotIn("personality", packet)

    def test_only_the_explanation_with_distinct_support_is_resolved(self):
        rows = competing()
        for state in ("unknown", "missing", "confirmed"):
            extended = rows + [evidence(6, "message", state, "separate"),
                               candidate(7, "x", "expression", "reply", 6)]
            expected = "supported" if state == "confirmed" else "ambiguous"
            self.assertEqual(states(extended), {"x": expected, "y": "ambiguous"})
            self.assertEqual(states(extended + [record(8, "withdraw", source=6)]),
                             {"x": "ambiguous", "y": "ambiguous"})
        both = extended + [evidence(8, "schedule", "confirmed", "schedule"),
                           candidate(9, "y", "timing", "reply", 8)]
        self.assertEqual(states(both), {"x": "supported", "y": "supported"})
        self.assertEqual(states(both + [record(10, "withdraw", source=1)]), states(both))

    def test_alias_or_derivation_cannot_create_an_independent_source(self):
        rows = competing() + [evidence(6, "receipt", "confirmed", "shared"),
                              evidence(7, "effect", "confirmed", "effect", parent=6),
                              candidate(8, "x", "expression", "reply", 7)]
        self.assertEqual(states(rows), {"x": "ambiguous", "y": "ambiguous"})
        self.assertEqual(view(rows)["candidates"][0]["roots"], ["shared"])
        self.assertFalse(states(rows + [record(9, "withdraw", source=6)]))

    def test_different_subjects_and_same_cause_are_independent_of_competition(self):
        rows = competing()[:4] + [candidate(5, "y", "timing", "other", 1),
                                 candidate(6, "z", "expression", "reply", 1)]
        self.assertEqual(states(rows), {"x": "supported", "y": "supported", "z": "supported"})
        self.assertEqual(states(rows + [candidate(7, "t", "listening", "reply", 1)]),
                         {"x": "ambiguous", "y": "supported", "z": "ambiguous", "t": "ambiguous"})

    def test_retiring_an_alternative_does_not_create_support(self):
        for source in (2, 3, 4):
            self.assertEqual(states(competing()+[record(6, "withdraw", source=source)]), {"y": "ambiguous"})
        rows = competing()[:4] + [record(5, "withdraw", source=4),
                                 candidate(6, "y", "timing", "reply", 1)]
        self.assertEqual(states(rows), {"y": "supported"})

    def test_counterevidence_has_priority_over_ambiguous_support(self):
        rows = competing()+[evidence(6, "message", "confirmed", "independent"),
                            candidate(7, "x", "expression", "reply", 6, "contradicts")]
        self.assertEqual(states(rows), {"x": "disputed", "y": "ambiguous"})
        self.assertEqual(view(rows)["disputed"], ["x"])
        self.assertEqual(states(rows+[record(8, "withdraw", source=3)]),
                         {"x": "rejected", "y": "ambiguous"})
