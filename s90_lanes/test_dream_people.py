"""Person, time, polarity and support changes within one host stream."""
from contextlib import closing
from unittest import TestCase

from s90_integrated.schema import ContractError
from s90_lanes.dream_worker import DreamWorker


def event(key, subject, at, polarity="positive"):
    return dict(id=key, version=1, actor="owner", subject=subject, predicate="练琴",
                at_utc=at, polarity=polarity, factuality="asserted", state="active")


def obtain(worker, revision, rows):
    worker.submit(rows, revision=revision, expires_utc=500)
    if not worker.wait(3):
        raise TimeoutError("proposal worker did not settle")
    return {item["kind"]: item for item in worker.take(revision=revision)["candidates"]}


class PeopleTests(TestCase):
    def test_alternate_person_and_time_track_separate_supports(self):
        # Only the first two rows agree in polarity. The latest observed
        # person and time are supplied by different alternate witnesses.
        rows = [event("p", "乙", 300), event("t", "甲", 200),
                event("anchor", "甲", 300, "negated")]
        with closing(DreamWorker(scope="private", actor="owner", clock=lambda: 400)) as bg:
            before = obtain(bg, 1, rows)
            self.assertEqual(len(before), 6)
            for key, (who, when, sign, support) in {
                "reflection": ("甲", 300, "negated", []),
                "counterfactual": ("甲", 300, "positive", []),
                "alternate_subject": ("乙", 300, "negated", [["p", 1]]),
                "alternate_time": ("甲", 200, "negated", [["t", 1]]),
                "association": ("乙", 300, "positive", []),
                "recombination": ("甲", 300, "positive", []),
            }.items():
                item = before[key]
                self.assertEqual((item["subject"], item["at_utc"], item["polarity"], item["supports"]),
                                 (who, when, sign, support))
                self.assertEqual(item["factuality"], "hypothetical")
                self.assertFalse(item["memory_eligible"] or item["reality_write"])

        for i, field in enumerate(("alternate_subject", "alternate_time")):
            with closing(DreamWorker(scope="private", actor="owner", clock=lambda: 400)) as bg:
                self.assertEqual(obtain(bg, 1, rows), before)
                edited = rows.copy()
                edited[i] = dict(rows[i], version=2)
                after = obtain(bg, 2, edited)
                self.assertEqual({k for k in before if before[k]["id"] != after[k]["id"]},
                                 {"association", "recombination", field})
                edited[i] = dict(edited[i], version=3, state="withdrawn")
                removed = obtain(bg, 3, edited)
                self.assertEqual(before.keys() - removed.keys(), {"association", "recombination", field})

    def test_failed_clock_after_announcement_cannot_revive_previous_person(self):
        now = 400
        with closing(DreamWorker(scope="private", actor="owner", clock=lambda: now)) as bg:
            bg.submit([event("one", "甲", 100)], revision=1, expires_utc=410)
            self.assertTrue(bg.wait(3))
            with self.assertRaises(ContractError):
                bg.take(revision=3)
            with self.assertRaises(ContractError):
                bg.take(revision=1)
            now = None
            with self.assertRaises(ContractError):
                bg.submit([event("two", "乙", 100)], revision=3, expires_utc=410)
            now = 401
            for revision in (1, 2, 3):
                with self.assertRaises(ContractError):
                    bg.take(revision=revision)
            new = obtain(bg, 4, [event("three", "丙", 100)])
            self.assertEqual([row["subject"] for row in new.values()], ["丙", "丙"])
