"""Feedback-to-history contract on a private local stream."""
from unittest import TestCase

from s90_integrated.schema import ContractError
from scripts.calibrate_evolution_feedback import (BASE, CASES, DAY, NOW, REVIEWER, SCOPE, example,
                                                  baseline, batch, record)


def session():
    from s90_lanes.evolution_feedback import FeedbackEvolution
    return FeedbackEvolution(**SCOPE, reviewer=REVIEWER, initial_traits=BASE["initial_traits"])


def read(book, rows, *, through=None, now=NOW, **command):
    return book.project(rows, through=len(rows) if through is None else through,
                        now_utc=now, command=command or None)


def approve(book, rows, key, now=NOW):
    return read(book, rows, now=now, action="review", reviewer=REVIEWER, proposal=key, decision="approve")


def publish(book, rows, key, now=NOW):
    return read(book, rows, now=now, action="publish", reviewer=REVIEWER, proposal=key)


class EvolutionFeedbackTests(TestCase):
    def test_independent_originals_only(self):
        for name in CASES:
            rows = example(name)
            self.assertEqual(baseline(rows), 1)
            packet = read(session(), rows)
            self.assertEqual(len(packet["pending"]), int(name == "independent"), name)
            self.assertEqual(packet["current"]["revision"], 1)
            self.assertNotIn("慢慢说", str(packet))
            self.assertNotIn("喜欢", str(packet))

    def test_pending_review_publication_and_withdrawal(self):
        book, rows = session(), example("independent")
        self.assertFalse(read(book, rows[:7], now=7)["pending"])
        key = read(book, rows)["pending"][0]["id"]
        with self.assertRaises(ContractError):
            publish(book, rows, key)
        self.assertEqual(approve(book, rows, key)["current"]["revision"], 1)
        published = publish(book, rows, key)["current"]
        self.assertEqual(published["traits"]["tone"], "warm")
        self.assertEqual(published["revision"], 2)
        with self.assertRaises(ContractError):
            publish(book, rows, key)
        rows.append(record(15, "undo", actor="owner", claim=7, at_utc=NOW+1))
        after = read(book, rows, now=NOW+1)
        self.assertEqual(after["current"]["traits"]["tone"], "plain")
        self.assertEqual(after["current"]["revision"], 3)
        self.assertEqual(after["current"]["rollback_of"], "edition-2")
        self.assertEqual(read(book, rows, now=NOW+1), after)
        with self.assertRaises(ContractError):
            publish(book, rows, key, now=NOW+1)

    def test_abandoned_axis_requires_exactly_new_history_after_rollback(self):
        for action in ("manual", "retire"):
            with self.subTest(action=action):
                rows, book = example("independent"), session()
                original = read(book, rows)["pending"][0]["id"]
                approve(book, rows, original)
                publish(book, rows, original)
                if action == "manual":
                    read(book, rows, action="rollback", reviewer=REVIEWER, edition="edition-1")
                else:
                    rows.append(record(15, "undo", actor="owner", claim=7, at_utc=NOW))
                    read(book, rows)
                rows.extend(batch(len(rows)+1, DAY*2, "work"))
                self.assertFalse(read(book, rows, now=DAY*2+100)["pending"])
                rows.extend(batch(len(rows)+1, DAY*3, "home"))
                now = DAY*3+100
                pending = read(book, rows, now=now)["pending"]
                self.assertEqual(len(pending), 1)
                self.assertEqual(len(pending[0]["sources"]), 2)
                key = pending[0]["id"]
                self.assertNotEqual(key, original)
                with self.assertRaises(ContractError):
                    publish(book, rows, key, now=now)
                approve(book, rows, key, now=now)
                self.assertEqual(publish(book, rows, key, now=now)["current"]["revision"], 4)

    def test_announced_gap_and_wrong_mark_before_publication(self):
        book, rows = session(), example("independent")
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        with self.assertRaises(ContractError):
            read(book, rows, through=15, action="publish", reviewer=REVIEWER, proposal=key)
        with self.assertRaises(ContractError):
            publish(book, rows, key)
        rows.append(record(15, "invalidate", receipt=4, evidence="stop", at_utc=NOW))
        with self.assertRaises(ContractError):
            publish(book, rows, key)
        self.assertEqual(read(book, rows)["current"]["revision"], 1)

        book, rows = session(), example("independent")
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        for mark in (dict(value="direct"), dict(right=True), dict(occasion="home")):
            changed = rows.copy()
            changed[11] = dict(rows[11], **mark)
            with self.assertRaises(ContractError):
                publish(book, changed, key)
        for reviewer in ("owner", "assistant", None):
            with self.assertRaises(ContractError):
                read(book, rows, action="publish", reviewer=reviewer, proposal=key)
        self.assertEqual(publish(book, rows, key)["current"]["revision"], 2)

    def test_visibility_expiry_and_overlapping_objections(self):
        for index in (0, 5, 6):
            with self.subTest(index=index):
                rows, book = example("independent"), session()
                rows[index]["expires_utc"] = NOW + 1
                key = read(book, rows)["pending"][0]["id"]
                approve(book, rows, key)
                publish(book, rows, key)
                after = read(book, rows, now=NOW+1)
                self.assertEqual(after["current"]["revision"], 3)
                self.assertEqual(after["current"]["traits"]["tone"], "plain")
                with self.assertRaises(ContractError):
                    read(book, rows, now=NOW)

        for action in ("correct", "reject"):
            book, rows = session(), example("independent")
            key = read(book, rows)["pending"][0]["id"]
            approve(book, rows, key)
            comment = dict(rows[5], seq=15, id="other", at_utc=NOW)
            claim = dict(rows[6], seq=16, source=15, at_utc=NOW, assessment=action)
            rows.extend([comment, claim])
            with self.assertRaises(ContractError):
                publish(book, rows, key)
            self.assertEqual(read(book, rows)["current"]["revision"], 1)

    def test_only_visible_exact_approved_annotations(self):
        for index, delta in ((0, dict(allow_context=False)), (5, dict(allow_context=False)),
                             (6, dict(assessment="reject")), (6, dict(assessment="correct")),
                             (6, dict(about="effect")), (4, dict(right=4)), (4, dict(value="direct")),
                             (4, dict(occasion="work"))):
            rows = example("independent")
            rows[index].update(delta)
            self.assertFalse(read(session(), rows)["pending"])
        for index, delta in ((0, dict(agent="other")), (4, dict(left=1)), (4, dict(left=True)),
                             (4, dict(trait="mood")), (4, dict(value="extra")),
                             (5, dict(occasion="work")), (6, dict(start=1))):
            rows = example("independent")
            rows[index].update(delta)
            with self.assertRaises(ContractError):
                read(session(), rows)

    def test_same_pair_must_meet_all_requirements(self):
        # Endpoints use one context. A third context in the middle is
        # less than a day away from both endpoints.
        rows = batch(1, 0, "home")+batch(8, DAY//2, "work")+batch(15, DAY, "home")
        self.assertFalse(read(session(), rows)["pending"])
        rows[18]["occasion"] = "work"
        self.assertEqual(len(read(session(), rows)["pending"]), 1)
        rows[14]["reply"] = 6
        self.assertFalse(read(session(), rows)["pending"])

    def test_all_three_support_conditions_include_one_day_boundary(self):
        for distance in (DAY-1, DAY, DAY+1):
            rows = batch(1, 0, "home")+batch(8, distance-7, "work")
            self.assertEqual(len(read(session(), rows)["pending"]), int(distance >= DAY))

    def test_objection_then_undo_requires_fresh_review(self):
        book, rows = session(), example("independent")
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        rows.extend([dict(rows[5], seq=15, id="other", at_utc=NOW),
                     dict(rows[6], seq=16, source=15, at_utc=NOW, assessment="reject")])
        with self.assertRaises(ContractError):
            publish(book, rows, key)
        rows.append(record(17, "undo", claim=16, actor="owner", at_utc=NOW))
        with self.assertRaises(ContractError):
            publish(book, rows, key)
        pending = read(book, rows, action="reconsider", reviewer=REVIEWER, proposal=key)["pending"]
        self.assertEqual(len(pending), 1)
        fresh = pending[0]["id"]
        self.assertNotEqual(key, fresh)
        with self.assertRaises(ContractError):
            publish(book, rows, fresh)
        approve(book, rows, fresh)
        self.assertEqual(publish(book, rows, fresh)["current"]["revision"], 2)

    def test_coalesced_and_stepped_objections_have_identical_effects(self):
        for third in ("reject", "approve"):
            rows = example("independent")
            if third == "reject":
                rows.extend([dict(rows[5], seq=15, id="other", at_utc=NOW+1),
                             dict(rows[6], seq=16, source=15, at_utc=NOW+2, assessment="reject")])
            else:
                rows.extend(batch(15, NOW, "other"))
            claim = len(rows)
            rows.append(record(claim+1, "undo", claim=claim, actor="owner", at_utc=NOW+30))
            values = []
            for stepped in (True, False):
                book = session()
                key = read(book, rows[:14])["pending"][0]["id"]
                approve(book, rows[:14], key)
                if stepped:
                    for i in range(15, len(rows)):
                        read(book, rows[:i], now=rows[i-1]["at_utc"])
                with self.subTest(third=third, stepped=stepped), self.assertRaises(ContractError):
                    publish(book, rows, key, now=NOW+30)
                values.append(read(book, rows, now=NOW+30))
            self.assertEqual(values[0], values[1])

    def test_customer_objection_does_not_publish_or_roll_back_without_lost_support(self):
        book, rows = session(), example("independent")
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        original = publish(book, rows, key)
        rows.extend([dict(rows[5], seq=15, id="other", at_utc=NOW),
                     dict(rows[6], seq=16, source=15, at_utc=NOW, assessment="reject")])
        self.assertEqual(read(book, rows)["current"], original["current"])
        rows.append(record(17, "withdraw", id=rows[0]["id"], speaker="assistant", version=2,
                           at_utc=NOW))
        self.assertEqual(read(book, rows)["current"]["traits"]["tone"], "plain")

    def test_later_length_edition_loses_its_ancestor(self):
        rows, book = example("independent"), session()
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)
        publish(book, rows, key)
        for i, place in enumerate(("home", "work")):
            rows.extend(batch(len(rows)+1, (2+i)*DAY, place, value="brief", trait="length"))
        stamp = DAY*4
        key = read(book, rows, now=stamp)["pending"][0]["id"]
        approve(book, rows, key, now=stamp)
        self.assertEqual(publish(book, rows, key, now=stamp)["current"]["traits"],
                         {"tone":"warm", "length":"brief"})
        rows.append(record(29, "undo", claim=14, actor="owner", at_utc=stamp))
        result = read(book, rows, now=stamp)
        self.assertEqual(result["current"]["revision"], 4)
        self.assertEqual(result["current"]["traits"], BASE["initial_traits"])
        self.assertFalse(result["pending"])
        with self.assertRaises(ContractError):
            read(book, rows, now=stamp, action="rollback", edition="edition-2", reviewer=REVIEWER)

    def test_parallel_publication_one_winner(self):
        from concurrent.futures import ThreadPoolExecutor
        rows, book = example("independent"), session()
        key = read(book, rows)["pending"][0]["id"]
        approve(book, rows, key)

        def attempt(_):
            try:
                return publish(book, rows, key)["current"]["revision"]
            except ContractError:
                return 0

        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sorted(pool.map(attempt, range(12))), [0]*11 + [2])

    def test_approval_cannot_move_across_stream_or_display_annotation(self):
        rows = example("independent")
        key = read(session(), rows)["pending"][0]["id"]
        for change in ("occasion", "stream", "scope"):
            other = dict(SCOPE)
            if change == "occasion":
                other_rows = [dict(row, occasion="trip") if i == 4 else row for i, row in enumerate(rows)]
            else:
                other[change] = "elsewhere"
                other_rows = [dict(row, **other) for row in rows]
            from s90_lanes.evolution_feedback import FeedbackEvolution
            book = FeedbackEvolution(**other, reviewer=REVIEWER, initial_traits=BASE["initial_traits"])
            shifted = read(book, other_rows)["pending"][0]["id"]
            self.assertNotEqual(shifted, key)
            with self.assertRaises(ContractError):
                approve(book, other_rows, key)
