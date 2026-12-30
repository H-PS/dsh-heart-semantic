"""A feedback journal of up to 256 rows may contain over 64 distinct claims."""
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.indexed_evolution import IndexedFeedbackEvolution
from s90_lanes.evolution_batches import BatchedFeedbackEvolution
from s90_lanes.personality_evolution import PersonalityEvolution
from s90_lanes.test_indexed_evolution import session, read, approve, publish
from scripts.calibrate_evolution_feedback import DAY, NOW, REVIEWER, example, batch, record


STAMP = 3*DAY


def history(count, late=False):
    rows = example("independent")[:7 if late else 14]
    for _ in range(count-2):
        seq = len(rows)+1
        rows.extend([dict(rows[5], seq=seq, id=f"m{seq}", at_utc=NOW+seq),
                     dict(rows[6], seq=seq+1, source=seq, at_utc=NOW+seq+1)])
    if late:
        rows.extend(batch(len(rows)+1, 2*DAY, "work"))
    return rows


class BatchTests(TestCase):
    def test_65_claims_preserve_first_and_last_for_approval(self):
        rows = history(65)
        book = session(BatchedFeedbackEvolution)
        p, = read(book, rows, now=STAMP)["pending"]
        self.assertEqual(len(p["sources"]), 65)
        self.assertEqual(len(set(p["evidence"])), 65)
        approve(book, rows, p["id"], STAMP)
        self.assertEqual(publish(book, rows, p["id"], STAMP)["current"]["revision"], 2)
        rows.append(record(141, "undo", claim=140, actor="owner", at_utc=STAMP))
        self.assertEqual(read(book, rows, now=STAMP)["current"]["rollback_of"], "edition-2")

    def test_many_claims_before_second_root_form_one_candidate(self):
        rows = history(123, late=True)
        self.assertEqual(len(rows), 256)
        book = session(BatchedFeedbackEvolution)
        self.assertFalse(read(book, rows[:-7], now=DAY*2)["pending"])
        view = read(book, rows, now=STAMP)
        self.assertEqual(len(view["pending"]), 1)
        self.assertEqual(len(view["pending"][0]["sources"]), 123)
        self.assertEqual([t["kind"] for t in view["timeline"]], ["candidate"])
        self.assertEqual(view, read(book, rows, now=STAMP))

    def test_denser_tail_does_not_hide_withdrawal_of_published_source(self):
        rows = history(65)
        book = session(BatchedFeedbackEvolution)
        key = read(book, rows[:14])["pending"][0]["id"]
        approve(book, rows[:14], key)
        publish(book, rows[:14], key)
        self.assertEqual(read(book, rows, now=STAMP)["current"]["revision"], 2)
        rows.append(record(141, "undo", claim=7, actor="owner", at_utc=STAMP))
        after = read(book, rows, now=STAMP)
        self.assertEqual(after["current"]["revision"], 3)
        self.assertEqual(after["current"]["traits"]["tone"], "plain")
        self.assertFalse(after["pending"])

    def test_size_bound_and_same_view_at_boundary(self):
        original = PersonalityEvolution.propose
        sizes = []

        def record_size(book, support, **kwargs):
            sizes.append(len(support))
            return original(book, support, **kwargs)

        for late in (False, True):
            for n in (2, 64, 65, 122, 123):
                with self.subTest(late=late, n=n):
                    rows = history(n, late)
                    sizes.clear()
                    with patch.object(PersonalityEvolution, "propose", record_size):
                        packet = read(session(BatchedFeedbackEvolution), rows, now=STAMP)
                    self.assertLessEqual(max(sizes), 64)
                    self.assertEqual(len(packet["pending"][0]["sources"]), n)
                    if n <= 64:
                        self.assertEqual(packet, read(session(IndexedFeedbackEvolution), rows, now=STAMP))
                    elif late:
                        self.assertEqual(sizes[:2], [64, n-64])

    def test_one_time_and_no_temporary_nomination_in_first_large_delivery(self):
        original = PersonalityEvolution.propose
        events = []

        def observe(book, support, **kwargs):
            result = original(book, support, **kwargs)
            events.append((kwargs["now_utc"], len(support),
                           [len(p["sources"]) for p in result["candidates"]]))
            return result

        rows = history(65, late=True)
        stamp = rows[-1]["at_utc"]
        with patch.object(PersonalityEvolution, "propose", observe):
            read(session(BatchedFeedbackEvolution), rows, now=stamp)
        self.assertEqual(events, [(stamp, 64, []), (stamp, 1, [65])])

    def test_intervening_objection_without_new_support_revokes_approval(self):
        rows = history(65, True)
        book = session(BatchedFeedbackEvolution)
        key = read(book, rows, now=STAMP)["pending"][0]["id"]
        approve(book, rows, key, STAMP)
        seq = len(rows)+1
        rows.extend([dict(rows[5], id="correction", seq=seq, at_utc=STAMP),
                     dict(rows[6], seq=seq+1, source=seq, at_utc=STAMP, assessment="correct"),
                     record(seq+2, "undo", actor="owner", claim=seq+1, at_utc=STAMP)])
        with self.assertRaisesRegex(ContractError, "approved review required"):
            publish(book, rows, key, STAMP)
        new, = read(book, rows, action="reconsider", reviewer=REVIEWER, proposal=key, now=STAMP)["pending"]
        self.assertNotEqual(new["id"], key)
        self.assertEqual(len(new["sources"]), 65)
        with self.assertRaises(ContractError):
            publish(book, rows, new["id"], STAMP)

    def test_full_history_not_last_batch_or_only_one_context(self):
        for change in ("different", "same", "thread", "expired"):
            with self.subTest(change=change):
                rows = history(123, late=True)
                if change == "different":
                    rows[-3]["value"] = "direct"
                elif change == "same":
                    rows[-3]["occasion"] = "home"
                elif change == "thread":
                    rows[-7]["reply"] = 6
                else:
                    rows[0]["expires_utc"] = 2*DAY
                view = read(session(BatchedFeedbackEvolution), rows, now=STAMP)
                self.assertEqual(view["pending"], [])
                self.assertEqual(view["timeline"], [])

    def test_stepped_and_merged_observations_before_and_after_64(self):
        for late in (False, True):
            with self.subTest(late=late):
                rows = history(65, late)
                left = session(BatchedFeedbackEvolution)
                for end in (7, 14, 128, 132, 136, 138, 139):
                    read(left, rows[:end], now=rows[end-1]["at_utc"])
                self.assertEqual(read(left, rows, now=STAMP),
                                 read(session(BatchedFeedbackEvolution), rows, now=STAMP))

    def test_crossing_batch_boundary_then_undo_cannot_restore_old_approval(self):
        rows = history(65)
        book = session(BatchedFeedbackEvolution)
        approved, = read(book, rows[:-2], now=STAMP)["pending"]
        approve(book, rows[:-2], approved["id"], STAMP)
        rows.append(record(141, "undo", claim=140, actor="owner", at_utc=STAMP))
        with self.assertRaisesRegex(ContractError, "approved review required"):
            publish(book, rows, approved["id"], STAMP)
        new, = read(book, rows, action="reconsider", reviewer=REVIEWER,
                    proposal=approved["id"], now=STAMP)["pending"]
        self.assertNotEqual(new["id"], approved["id"])
        self.assertEqual(new["sources"], approved["sources"])

    def test_invalid_or_missing_final_source_does_not_stage_any_rows(self):
        rows = history(123, late=True)
        for failure in ("gap", "span"):
            book = session(BatchedFeedbackEvolution)
            tail = rows[:-1] if failure == "gap" else [*rows[:-1], dict(rows[-1], start=True)]
            with self.assertRaises(ContractError):
                read(book, tail, now=STAMP, through=256)
            self.assertEqual(book._book.snapshot()["proposals"], [])
            self.assertFalse(book._book._rows)
            if failure == "gap":
                self.assertEqual(len(read(book, rows, now=STAMP)["pending"][0]["sources"]), 123)
            else:
                with self.assertRaises(ContractError):
                    read(book, rows, now=STAMP)

    def test_oldest_source_expiry_retires_dense_edition(self):
        rows = history(122, late=True)
        rows[5]["expires_utc"] = STAMP+1
        book = session(BatchedFeedbackEvolution)
        key = read(book, rows, now=STAMP)["pending"][0]["id"]
        approve(book, rows, key, STAMP)
        publish(book, rows, key, STAMP)
        packet = read(book, rows, now=STAMP+1)
        self.assertEqual(packet["current"]["rollback_of"], "edition-2")
        self.assertFalse(packet["pending"])

    def test_complete_delivery_keeps_new_axis_independent(self):
        rows = history(65, late=True)
        rows.extend(batch(141, STAMP, "study", trait="length", value="brief"))
        rows.extend(batch(148, STAMP+DAY, "work", trait="length", value="brief"))
        book = session(BatchedFeedbackEvolution)
        stamp = STAMP+DAY+200
        view = read(book, rows, now=stamp)
        pending = {p["trait"]: p for p in view["pending"]}
        self.assertEqual({k: len(v["sources"]) for k, v in pending.items()},
                         {"length": 2, "tone": 65})
        key = pending["length"]["id"]
        approve(book, rows, key, stamp)
        rows.append(record(155, "invalidate", receipt=5, evidence="end", at_utc=stamp))
        view = publish(book, rows, key, stamp)
        self.assertEqual(view["current"]["traits"], {"tone": "plain", "length": "brief"})
        self.assertEqual(view["pending"], [])

    def test_single_root_slice_never_nominates_even_with_an_interleaved_objection(self):
        rows = history(65, late=True)
        rows[6]["assessment"] = "reject"
        # Still have 65 approvals after one further reply.
        rows.extend([dict(rows[5], id="last", seq=141, at_utc=STAMP),
                     dict(rows[6], seq=142, source=141, at_utc=STAMP, assessment="approve")])
        book = session(BatchedFeedbackEvolution)
        blocked = read(book, rows, now=STAMP)
        self.assertFalse(blocked["pending"])
        self.assertFalse(blocked["timeline"])
        rows.append(record(143, "undo", actor="owner", claim=7, at_utc=STAMP))
        unblocked = read(book, rows, now=STAMP)
        self.assertEqual(len(unblocked["pending"][0]["sources"]), 65)
        self.assertEqual([e["kind"] for e in unblocked["timeline"]], ["candidate"])
