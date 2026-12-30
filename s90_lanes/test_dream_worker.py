"""Opt-in local dream proposal and supersession contract."""
from copy import deepcopy
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.dreaming import DreamSession
from s90_lanes.test_dreaming import EVENTS


def panels():
    return (EVENTS, EVENTS[:2] + [dict(EVENTS[2], polarity="negated")],
            [dict(EVENTS[0], polarity="negated")], [dict(row, state="withdrawn") for row in EVENTS])


class ProposalTests(TestCase):
    def test_proposals_are_accepted_by_the_original_projector(self):
        from s90_lanes.dream_worker import propose
        session = DreamSession(scope="private", actor="owner")
        for events, expected in zip(panels(), (6, 6, 2, 0), strict=True):
            original = deepcopy(events)
            requests = propose(events, actor="owner", now_utc=400, limit=6)
            self.assertEqual(len(requests), expected)
            self.assertEqual(len(set(r["kind"] for r in requests)), expected)
            self.assertEqual(requests, propose(events[::-1], actor="owner", now_utc=400, limit=6))
            packet = session.project(events, requests, now_utc=400)
            self.assertEqual(packet["reality"]["write_count"], 0)
            self.assertFalse(packet["memory_eligible"])
            for item in packet["candidates"]:
                self.assertEqual(item["factuality"], "hypothetical")
                self.assertFalse(item["memory_eligible"] or item["reality_write"])
                for key, version in item["sources"]:
                    src, = [e for e in events if e["id"] == key]
                    self.assertEqual(src["version"], version)
                    self.assertEqual(src["state"], "active")
                    self.assertEqual(item["polarity"] != src["polarity"], item["kind"] == "counterfactual")
            self.assertEqual(events, original)


class WorkerTests(TestCase):
    def worker(self):
        from s90_lanes.dream_worker import DreamWorker
        self.now = 400
        worker = DreamWorker(scope="private", actor="owner", clock=lambda: self.now, limit=6)
        self.addCleanup(worker.close)
        return worker

    def test_in_flight_withdrawal_hides_ready_packet(self):
        from s90_lanes import dream_worker as module
        worker = self.worker()
        started, finish = Event(), Event()
        ran = []
        real = module.propose
        def blocked(*args, **kwargs):
            ran.append(get_ident())
            started.set()
            if not finish.wait(5):
                raise RuntimeError("worker never released")
            return real(*args, **kwargs)
        with patch.object(module, "propose", blocked):
            try:
                worker.submit(EVENTS, revision=1, expires_utc=410)
                self.assertTrue(started.wait(3))
                self.assertNotEqual(ran, [get_ident()])
                worker.withdraw(revision=2)
            finally:
                finish.set()
            self.assertTrue(worker.wait(3))
        with self.assertRaises(ContractError):
            worker.take(revision=1)
        with self.assertRaises(ContractError):
            worker.submit(EVENTS, revision=1, expires_utc=410)

    def test_latest_is_frozen_and_consumed_once(self):
        worker = self.worker()
        mutable = deepcopy(EVENTS)
        worker.submit(mutable, revision=1, expires_utc=410)
        mutable[0]["predicate"] = "different"
        self.assertTrue(worker.wait(3))
        packet = worker.take(revision=1)
        self.assertEqual(len(packet["candidates"]), 6)
        self.assertEqual(packet["binding"], dict(scope="private", actor="owner"))
        self.assertNotIn("different", [p for row in packet["candidates"] for p in row["predicate"]])
        with self.assertRaises(TypeError):
            packet["candidates"].clear()
        with self.assertRaises(ContractError):
            worker.take(revision=1)

    def test_newer_host_observation_prevents_old_result_resurrection(self):
        worker = self.worker()
        worker.submit(EVENTS, revision=1, expires_utc=410)
        self.assertTrue(worker.wait(3))
        with self.assertRaises(ContractError):
            worker.take(revision=3)
        with self.assertRaises(ContractError):
            worker.take(revision=1)
        with self.assertRaises(ContractError):
            worker.submit(EVENTS, revision=2, expires_utc=410)
        worker.submit(panels()[2], revision=3, expires_utc=410)
        self.assertTrue(worker.wait(3))
        self.assertEqual(len(worker.take(revision=3)["candidates"]), 2)

    def test_failed_projection_does_not_reopen_previous_or_block_new_work(self):
        from s90_lanes import dream_worker as module
        worker = self.worker()
        worker.submit(EVENTS, revision=1, expires_utc=410)
        self.assertTrue(worker.wait(3))
        with patch.object(module, "propose", side_effect=RuntimeError("projection failed")):
            worker.submit(EVENTS, revision=2, expires_utc=410)
            self.assertTrue(worker.wait(3))
        for revision in (1, 2):
            with self.assertRaises(ContractError):
                worker.take(revision=revision)
        worker.submit(EVENTS, revision=3, expires_utc=410)
        self.assertTrue(worker.wait(3))
        self.assertEqual(len(worker.take(revision=3)["candidates"]), 6)

    def test_coalescing_discards_superseded_work_before_proposal(self):
        from s90_lanes import dream_worker as module
        worker = self.worker()
        started, finish = Event(), Event()
        seen = []
        real = module.propose

        def blocked(events, **kwargs):
            seen.append(events[0]["version"])
            started.set()
            if not finish.wait(5):
                raise RuntimeError("worker never released")
            return real(events, **kwargs)

        with patch.object(module, "propose", blocked):
            try:
                worker.submit(EVENTS, revision=1, expires_utc=410)
                self.assertTrue(started.wait(3))
                for revision in range(2, 34):
                    worker.submit([dict(EVENTS[0], version=revision)], revision=revision, expires_utc=410)
                self.assertFalse(worker.wait(0))
                with self.assertRaises(ContractError):
                    worker.take(revision=1)
            finally:
                finish.set()
            self.assertTrue(worker.wait(3))
        self.assertEqual(seen, [1, 33])
        packet = worker.take(revision=33)
        self.assertEqual(packet["candidates"][0]["sources"], [["e_walk", 33]])

    def test_invalid_newer_snapshots_suppress_previous(self):
        for bad in ([dict(EVENTS[0], state="withdrawn", actor="foreign")],
                    [dict(EVENTS[0], factuality="reported")],
                    [dict(EVENTS[0], at_utc=401)], [dict(EVENTS[0], version=True)],
                    [EVENTS[0]] * 2, [EVENTS[0]] * 129, [dict(EVENTS[0], extra="bad")]):
            worker = self.worker()
            worker.submit(EVENTS, revision=1, expires_utc=410)
            self.assertTrue(worker.wait(3))
            with self.assertRaises(ContractError):
                worker.submit(bad, revision=2, expires_utc=410)
            for revision in (1, 2):
                with self.assertRaises(ContractError):
                    worker.take(revision=revision)
            worker.close()

    def test_no_read_after_expiry_rewind_or_shutdown(self):
        worker = self.worker()
        for revision, stamp in ((1, 410), (2, 409)):
            self.now = 400 if revision == 1 else 410
            worker.submit(EVENTS, revision=revision, expires_utc=self.now + 10)
            self.assertTrue(worker.wait(3))
            self.now = stamp
            with self.assertRaises(ContractError):
                worker.take(revision=revision)
            self.now = 411
            with self.assertRaises(ContractError):
                worker.take(revision=revision)
        worker.submit(EVENTS, revision=3, expires_utc=430)
        worker.close()
        with self.assertRaises(ContractError):
            worker.take(revision=3)
        with self.assertRaises(ContractError):
            worker.submit(EVENTS, revision=4, expires_utc=430)

    def test_invalid_read_clock_invalidates_its_revision(self):
        for value in (None, True, -1, OSError("no clock")):
            with self.subTest(value=value):
                worker = self.worker()
                worker.submit(EVENTS, revision=1, expires_utc=410)
                self.assertTrue(worker.wait(3))

                def clock():
                    if isinstance(value, OSError):
                        raise value
                    return value

                worker._clock = clock
                with self.assertRaises(OSError if isinstance(value, OSError) else ContractError):
                    worker.take(revision=1)
                worker._clock = lambda: 401
                with self.assertRaises(ContractError):
                    worker.take(revision=1)
                worker.close()

    def test_failed_read_clock_must_not_erase_reentrant_replacement(self):
        worker = self.worker()
        worker.submit(EVENTS, revision=1, expires_utc=410)
        self.assertTrue(worker.wait(3))

        def clock():
            worker._clock = lambda: 401
            worker.submit(panels()[2], revision=2, expires_utc=410)
            raise OSError("unavailable")

        worker._clock = clock
        with self.assertRaises(OSError):
            worker.take(revision=1)
        self.assertTrue(worker.wait(3))
        self.assertEqual(len(worker.take(revision=2)["candidates"]), 2)

    def test_submission_captures_input_before_clock_callback(self):
        worker = self.worker()
        events = deepcopy(EVENTS)

        def clock():
            events[-1]["version"] = 2
            events.pop(0)
            return 400

        worker._clock = clock
        worker.submit(events, revision=1, expires_utc=410)
        self.assertTrue(worker.wait(3))
        worker._clock = lambda: 401
        packet = worker.take(revision=1)
        self.assertEqual(packet["reality"]["source_count"], 3)
        self.assertEqual(packet["candidates"][0]["sources"], [["e_sea", 1]])

    def test_withdrawal_inside_clock_cannot_publish_old_packet(self):
        worker = self.worker()
        worker.submit(EVENTS, revision=1, expires_utc=410)
        self.assertTrue(worker.wait(3))

        def clock():
            worker.withdraw(revision=2)
            return 401

        worker._clock = clock
        with self.assertRaises(ContractError):
            worker.take(revision=1)

    def test_newer_submit_inside_clock_wins(self):
        worker = self.worker()

        def clock():
            worker._clock = lambda: 401
            worker.submit(panels()[2], revision=2, expires_utc=410)
            return 401

        worker._clock = clock
        with self.assertRaises(ContractError):
            worker.submit(EVENTS, revision=1, expires_utc=410)
        self.assertTrue(worker.wait(3))
        self.assertEqual(len(worker.take(revision=2)["candidates"]), 2)

    def test_expiry_observed_while_in_flight_cannot_be_rewound(self):
        from s90_lanes import dream_worker as module
        worker = self.worker()
        started, finish = Event(), Event()
        real = module.propose

        def blocked(*args, **kwargs):
            started.set()
            if not finish.wait(5):
                raise RuntimeError("worker never released")
            return real(*args, **kwargs)

        with patch.object(module, "propose", blocked):
            try:
                worker.submit(EVENTS, revision=1, expires_utc=410)
                self.assertTrue(started.wait(3))
                self.now = 410
                with self.assertRaises(ContractError):
                    worker.take(revision=1)
            finally:
                finish.set()
            self.assertTrue(worker.wait(3))
        self.now = 409
        with self.assertRaises(ContractError):
            worker.take(revision=1)


class DomainTests(TestCase):
    def test_only_eligible_families_with_each_budget(self):
        from itertools import product
        from s90_lanes.dream_worker import propose
        base = EVENTS[0]
        for size, signs, variants in product((1, 2, 3, 4), range(16), range(4)):
            rows = [dict(base, id=f"e{i}", polarity="negated" if signs >> i & 1 else "positive",
                         subject=str(i) if variants & 1 else "same",
                         at_utc=i if variants & 2 else 0) for i in range(size)]
            wanted = ["reflection", "counterfactual"]
            if len({row["polarity"] for row in rows}) < size:
                wanted.extend(["association", "recombination"])
            if size > 1 and variants & 1:
                wanted.append("alternate_subject")
            if size > 1 and variants & 2:
                wanted.append("alternate_time")
            for limit in range(1, 7):
                branch = propose(rows, actor="owner", now_utc=400, limit=limit)
                self.assertEqual([r["kind"] for r in branch], wanted[:limit])
                pkt = DreamSession(scope="private", actor="owner").project(rows, branch, now_utc=400)
                self.assertEqual([r["kind"] for r in pkt["candidates"]], wanted[:limit])

    def test_foreign_event_reported_or_oversized_has_no_partial_result(self):
        from s90_lanes.dream_worker import propose
        for invalid in (None, True, 0, 7, 2.0):
            with self.assertRaises(ContractError):
                propose(EVENTS, actor="owner", now_utc=400, limit=invalid)
        for key, value in (("actor", "other"), ("factuality", "hypothetical"),
                           ("state", "unknown"), ("version", False), ("at_utc", None)):
            with self.assertRaises(ContractError):
                propose(EVENTS + [dict(EVENTS[0], id="extra", **{key: value})], actor="owner", now_utc=400)

    def test_only_one_consumer_obtains_packet(self):
        from concurrent.futures import ThreadPoolExecutor
        from s90_lanes.dream_worker import DreamWorker
        worker = DreamWorker(scope="private", actor="owner", clock=lambda: 400)
        self.addCleanup(worker.close)
        worker.submit(EVENTS, revision=1, expires_utc=401)
        self.assertTrue(worker.wait(3))

        def take(_):
            try:
                return len(worker.take(revision=1)["candidates"])
            except ContractError:
                return 0

        with ThreadPoolExecutor(max_workers=8) as pool:
            self.assertEqual(sorted(pool.map(take, range(32))), [0]*31 + [6])
