"""Cross-check intermediate support, not just the last nomination."""
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import feedback
from s90_lanes.evolution_feedback import FeedbackEvolution
from s90_lanes.indexed_evolution import IndexedFeedbackEvolution
from s90_lanes.test_evolution_feedback import approve, publish, read
from scripts.calibrate_evolution_feedback import BASE, DAY, NOW, REVIEWER, SCOPE, batch, example, record


def session(cls=IndexedFeedbackEvolution):
    return cls(**SCOPE, reviewer=REVIEWER, initial_traits=BASE["initial_traits"])


class IndexedEvolutionTests(TestCase):
    def test_one_validation_per_row_per_read(self):
        rows = example("independent")
        book = session()
        with patch.object(feedback, "_validate", wraps=feedback._validate) as validate:
            first = read(book, rows)
            self.assertEqual(validate.call_count, len(rows))
            self.assertEqual(read(book, rows), first)
            self.assertEqual(validate.call_count, 2*len(rows))

    def test_interrupted_approval_never_revives(self):
        rows = example("independent")
        book = session()
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        rows.extend([dict(rows[5], seq=15, id="other", at_utc=NOW),
                     dict(rows[6], seq=16, source=15, assessment="reject", at_utc=NOW),
                     record(17, "undo", actor="owner", claim=16, at_utc=NOW)])
        with self.assertRaisesRegex(ContractError, "approved review required"):
            publish(book, rows, key)
        fresh, = read(book, rows, action="reconsider", reviewer=REVIEWER, proposal=key)["pending"]
        self.assertNotEqual(fresh["id"], key)
        approve(book, rows, fresh["id"])
        self.assertEqual(publish(book, rows, fresh["id"])["current"]["revision"], 2)

    def assert_equivalent(self, rows, now=NOW, cuts=()):
        def trace(cls):
            book = session(cls)
            with patch.object(book, "_sync", wraps=book._sync) as sync:
                packets = [read(book, rows[:i], now=stamp) for i, stamp in cuts]
                packets.append(read(book, rows, now=now))
            return packets, [c.args for c in sync.call_args_list]
        self.assertEqual(trace(IndexedFeedbackEvolution), trace(FeedbackEvolution))

    def test_observations_follow_message_versions_and_ancestor_expiry(self):
        for delta in ("revision", "withdraw", "expiry", "private", "undo", "invalidate"):
            with self.subTest(delta=delta):
                rows = example("independent") + batch(15, DAY*2, "out", parent=6)
                when = 2*DAY+100
                if delta == "revision":
                    rows.append(dict(rows[0], version=2, seq=22, at_utc=when))
                elif delta == "withdraw":
                    rows.append(record(22, "withdraw", id=rows[5]["id"], version=2,
                                       speaker="owner", at_utc=when))
                elif delta == "expiry":
                    rows[0]["expires_utc"] = when
                elif delta == "private":
                    rows[0]["allow_context"] = False
                elif delta == "undo":
                    rows.append(record(22, "undo", claim=14, actor="owner", at_utc=when))
                else:
                    rows.append(record(22, "invalidate", receipt=3, evidence="stop", at_utc=when))
                rows.extend(batch(len(rows)+1, 3*DAY, "return", trait="length", value="brief"))
                for cuts in ((), ((7, NOW), (14, NOW)), ((14, when+1),)):
                    self.assert_equivalent(rows, 4*DAY, cuts)

    def test_missing_middle_receipt_and_invalidated_reconciliation(self):
        from s90_lanes.test_feedback_receipts import resolve
        rows = example("independent")
        display = rows[4]
        rows[4] = {k:v for k,v in display.items()
                   if k not in ("trait", "value", "occasion", "left", "right")}
        rows[4]["action"] = "unknown"
        rows.insert(5, resolve(rows[4], "displayed", trait="tone", value="warm",
                               occasion="home", left=2, right=5))
        rows[6].update(seq=7, at_utc=7)
        rows[7].update(seq=8, at_utc=8, source=7, display=6)
        rows[8:] = batch(9, DAY, "work")
        self.assertEqual(len(read(session(), rows)["pending"]), 1)
        for i in range(2, 7):
            tail = [record(16, "invalidate", receipt=i, evidence="stop", at_utc=NOW)]
            self.assert_equivalent(rows+tail, NOW+1, ((5, 5),))

    def test_disputed_corrections_and_other_claims(self):
        for delta in (dict(assessment="correct"), dict(assessment="reject", about="effect"),
                      dict(assessment="reject", start=0, end=2, quote="🎐"), {}):
            rows = example("independent")
            rows[6].update(assessment="correct")
            rows.extend([dict(rows[5], seq=15, id="other", at_utc=NOW),
                         dict(rows[6], seq=16, source=15, at_utc=NOW, **delta),
                         record(17, "undo", actor="owner", claim=7, at_utc=NOW)])
            self.assert_equivalent(rows, NOW+1, ((14, NOW),))
        rows = example("independent")
        for k in ("trait", "occasion", "value", "left", "right"):
            del rows[4][k]
        self.assert_equivalent(rows)

    def test_rejected_or_incomplete_extension_cannot_mutate_book(self):
        for failure in ("gap", "rewrite", "invalid"):
            rows, book = example("independent"), session()
            key = read(book, rows)["pending"][0]["id"]
            approve(book, rows, key)
            before = book._book.snapshot()
            tail = rows + [record(15, "undo", actor="owner", claim=7, at_utc=NOW)]
            if failure == "rewrite":
                tail[4] = dict(tail[4], occasion="changed")
            if failure == "invalid":
                tail.append(dict(tail[-1], seq=16))
            with self.assertRaises(ContractError):
                read(book, tail, through=16 if failure == "gap" else len(tail))
            self.assertEqual(book._book.snapshot(), before)
            with self.assertRaises(ContractError):
                publish(book, rows, key)
            if failure == "gap":
                tail.append(record(16, "undo", actor="owner", claim=14, at_utc=NOW))
                self.assertFalse(read(book, tail)["pending"])

    def test_automatic_rollback_and_fresh_support(self):
        rows, book = example("independent"), session()
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        publish(book, rows, key)
        rows.append(record(15, "undo", actor="owner", claim=7, at_utc=NOW+1))
        rows.extend(batch(16, 2*DAY, "home") + batch(23, 3*DAY, "work"))
        result = read(book, rows, now=4*DAY)
        self.assertEqual(result["current"]["rollback_of"], "edition-2")
        only, = result["pending"]
        self.assertEqual(len(only["sources"]), 2)
        with self.assertRaises(ContractError):
            publish(book, rows, key, now=4*DAY)
