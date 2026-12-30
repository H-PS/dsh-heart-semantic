"""Host publication failures, replay and controlled journal comparisons."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
from time import perf_counter_ns, process_time_ns
from unittest import TestCase
from unittest.mock import patch

from scripts import verify_focus49 as audit
from s90_integrated.schema import ContractError
from s90_lanes.integration import focus, focus_host, shadow


class Store:
    """In-memory test double for a single journal's conditional publication."""

    def __init__(self):
        self.head = self.latest = None
        self.writes = 0

    def save(self, previous, payload):
        if previous != self.head:
            return False
        self.head = sha256(payload).hexdigest()
        self.latest = payload
        self.writes += 1
        return True

    def options(self):
        return dict(checkpoint=self.latest, checkpoint_sha256=self.head)


class HostTests(TestCase):
    def setUp(self):
        self.store = Store()
        self.opts = dict(scope=audit.SCOPE, self_speaker=audit.OWNER, clock=lambda: 1,
                         publish=self.store.save)
        self.rows = [audit.post("old", "我订了咖啡。", True), audit.post("q", "我喝了咖啡。")]
        self.original = focus_host.create(**self.opts)
        self.root = self.original.begin(self.rows[:1])

    def resume(self, prefix=None, **args):
        return focus_host.resume(prefix=self.rows[:1] if prefix is None else prefix,
                                 **(self.opts | self.store.options() | args))

    def test_exact_prefix_before_decode_and_no_fallback(self):
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            for prefix in ([], self.rows, [dict(self.rows[0], text="我订了咖啡。 ")]):
                with self.assertRaises(ContractError):
                    self.resume(prefix)
            for overrides in (dict(checkpoint=None), dict(checkpoint_sha256=None),
                              dict(clock=lambda: 0), dict(self_speaker="peer"), dict(scope="else")):
                with self.assertRaises(ContractError):
                    self.resume(**overrides)
            with self.assertRaises(TypeError):
                focus_host.resume(prefix=self.rows[:1], **self.opts)
            self.assertIsNone(self.resume().begin(self.rows[:1]))
        with self.assertRaises(ContractError):
            focus_host.create(**self.opts).begin(self.rows[:1])
        self.assertEqual(self.store.writes, 1)

    def test_gap_quarantines_previous_handle_and_requires_reload(self):
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            with self.assertRaises(ContractError):
                self.original.begin([*self.rows, audit.post("next", "好的。")])
            with self.assertRaises(ContractError):
                self.original.snapshot(self.root)
        restored = self.resume()
        root = restored.begin(self.rows)
        self.assertIs(root, restored.begin([*self.rows, self.rows[1]]))
        self.assertEqual(self.store.writes, 2)
        self.assertFalse(restored.cancel(self.root))
        self.assertTrue(restored.claim_recall(root))
        self.assertTrue(restored.cancel(root))
        self.assertEqual(self.store.writes, 3)
        after = self.resume(self.rows)
        self.assertFalse(after.merge(root, [audit.ref(self.rows[0])]))
        child = audit.post("child", "我买了咖啡。", True, reply_to=["q", 1])
        after.begin([*self.rows, child])
        view = after.snapshot(after.begin([*self.rows, child, audit.post("fresh", "我喝了咖啡。")]))
        self.assertEqual(view["pco"]["intent_turns"], [0])
        self.assertEqual(view["sources"][1:3], [None, None])

    def test_stale_writers_never_return_root_or_overwrite_cancel(self):
        stale = self.resume()
        self.assertTrue(self.original.cancel(self.root))
        with self.assertRaises(ContractError):
            stale.begin(self.rows)
        restored = self.resume()
        view = restored.snapshot(restored.begin(self.rows))
        self.assertEqual(view["pco"]["intent_turns"], [])

    def test_lost_commit_ack_blocks_replay_and_reentrancy(self):
        def lost(previous, payload):
            with self.assertRaises(ContractError):
                session.snapshot(self.root)
            self.assertTrue(self.store.save(previous, payload))
            raise OSError("lost acknowledgement")

        session = self.resume(publish=lost)
        with self.assertRaises(OSError):
            session.begin(self.rows)
        with self.assertRaises(ContractError):
            session.begin(self.rows)
        self.assertIsNone(self.resume(self.rows).begin(self.rows))
        self.assertEqual(self.store.writes, 2)

    def test_publish_mutation_and_non_boolean_ack(self):
        def changed(previous, payload):
            self.rows.append(audit.post("third", "我撤回上一句。"))
            return True

        for writer in (lambda *_: 1, lambda *_: None, changed):
            session = self.resume(publish=writer)
            with self.assertRaises(ContractError):
                session.begin(self.rows)
            with self.assertRaises(ContractError):
                session.claim_recall(self.root)

    def test_cancel_failure_disables_previous_callback(self):
        session = self.resume(publish=lambda prev, body: self.store.writes < 2 and self.store.save(prev, body))
        root = session.begin(self.rows)
        self.assertTrue(session.claim_recall(root))
        with self.assertRaises(ContractError):
            session.cancel(root)
        with self.assertRaises(ContractError):
            session.merge(root, [audit.ref(self.rows[0])])

    def test_downgraded_decode_does_not_advance_stream(self):
        analyze = shadow.analyze_dialogue

        def fallback(*args):
            result = analyze(*args)
            return dict(result, diagnostics=dict(result["diagnostics"], selected="s90_integrated"))

        with patch.object(shadow, "analyze_dialogue", side_effect=fallback):
            with self.assertRaises(ContractError):
                self.original.begin(self.rows)
        with patch.object(shadow, "analyze_dialogue", side_effect=RuntimeError("decoder")):
            with self.assertRaises(RuntimeError):
                self.resume().begin(self.rows)
        self.assertEqual(self.store.writes, 1)
        self.assertTrue(self.resume().begin(self.rows))

    def test_expired_build_cannot_publish_a_skipped_control(self):
        # Callback TTL and evidence deadlines are independent. At t=2 the
        # message is still valid, so a retry can confirm the restriction.
        now = 1
        session = self.resume(clock=lambda: now, ttl=1)
        prefix = [self.rows[0], audit.post("edit", "我取消咖啡。", expires_at=4)]
        analyze = shadow.analyze_dialogue

        def delayed(*args, **kwargs):
            nonlocal now
            value = analyze(*args, **kwargs)
            now = 2
            return value

        with patch.object(shadow, "analyze_dialogue", delayed), self.assertRaises(ContractError):
            session.begin(prefix)
        self.assertEqual(self.store.writes, 1)
        with self.assertRaises(ContractError):
            session.begin(prefix)
        retry = self.resume(clock=lambda: now)
        self.assertTrue(retry.begin(prefix))
        self.assertEqual(json.loads(self.store.latest)["revisions"], [[0, 1]])
        now = 5
        restored = self.resume(prefix, clock=lambda: now)
        root = restored.begin([*prefix, self.rows[-1]])
        self.assertEqual(restored.snapshot(root)["pco"]["intent_turns"], [])
        self.assertFalse(restored.claim_recall(root))

    def test_non_dispatching_updates_still_publish(self):
        rows = self.rows[:1]
        with patch.object(shadow, "analyze_dialogue", side_effect=AssertionError):
            for update in (audit.post("peer", "好。", speaker="peer"),
                           audit.post("past", "嗯。", expires_at=1),
                           dict(audit.ref(self.rows[0]), version=2, withdrawn=True)):
                session = self.resume(rows)
                rows.append(update)
                self.assertIsNone(session.begin(rows))
                self.assertEqual(self.store.writes, len(rows))
                self.assertIsNone(self.resume(rows).begin(rows))

    def test_mutation_during_resume_duplicate_or_checkpoint_rejects_journal(self):
        rows = self.rows[:1]
        armed = False

        def changed():
            nonlocal armed
            if armed:
                armed = False
                rows.append(audit.post("cancel", "我撤回上一句。"))
            return 1

        armed = True
        with self.assertRaises(ContractError):
            self.resume(rows, clock=changed)
        rows = self.rows.copy()
        session = self.resume(clock=changed)
        checkpoint = focus.FocusSession.checkpoint

        def arm_clock(value):
            nonlocal armed
            armed = True
            return checkpoint(value)

        with patch.object(focus.FocusSession, "checkpoint", arm_clock), self.assertRaises(ContractError):
            session.begin(rows)
        self.assertEqual(self.store.writes, 1)
        rows = self.rows.copy()
        session = self.resume(clock=changed)
        root = session.begin(rows)
        armed = True
        with self.assertRaises(ContractError):
            session.begin(rows)
        with self.assertRaises(ContractError):
            session.snapshot(root)

    def test_expiry_during_successful_publication_never_reissues_callback(self):
        now = 1

        def slow(previous, payload):
            nonlocal now
            now = 2
            return self.store.save(previous, payload)

        session = self.resume(clock=lambda: now, publish=slow, ttl=1)
        self.assertIsNone(session.begin(self.rows))
        self.assertEqual(self.store.writes, 2)
        self.assertIsNone(session.begin(self.rows))
        self.assertIsNone(self.resume(self.rows, clock=lambda: now).begin(self.rows))


class TransactionTests(TestCase):
    """One synthetic owner, independent connections, no persistent conversation data."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "journal.db"
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE journal (slot INTEGER PRIMARY KEY, head TEXT, body BLOB, prefix TEXT)")
        self.rows = [audit.post("old", "我订了咖啡。", True)]
        self.now = 1
        self.opts = dict(scope=audit.SCOPE, self_speaker=audit.OWNER, clock=lambda: self.now)
        focus_host.create(**self.opts, publish=self.publisher(self.rows)).begin(self.rows)

    def publisher(self, rows, barrier=None, fail=None):
        prefix = json.dumps(rows)

        def publish(previous, payload):
            if barrier is not None:
                barrier.wait(timeout=10)
            values = (sha256(payload).hexdigest(), payload, prefix)
            with closing(sqlite3.connect(self.path)) as db, db:
                if previous is None:
                    cursor = db.execute("INSERT OR IGNORE INTO journal VALUES (1, ?, ?, ?)", values)
                else:
                    cursor = db.execute("UPDATE journal SET head=?, body=?, prefix=? WHERE slot=1 AND head=?",
                                        (*values, previous))
                changed = cursor.rowcount == 1
                if fail == "rollback":
                    raise OSError("before commit")
            if fail == "lost":
                raise OSError("after commit")
            return changed

        return publish

    def load(self):
        with closing(sqlite3.connect(self.path)) as db:
            head, body, rows = db.execute("SELECT head, body, prefix FROM journal WHERE slot=1").fetchone()
        return dict(checkpoint_sha256=head, checkpoint=body, prefix=json.loads(rows))

    def test_competing_extensions_leave_one_matched_journal_and_callback(self):
        before = self.load()
        barrier = Barrier(2)

        def attempt(key):
            rows = [*self.rows, audit.post(key, "我喝了咖啡。")]
            session = focus_host.resume(**self.opts, **before, publish=self.publisher(rows, barrier))
            try:
                return session.begin(rows).id
            except ContractError as err:
                self.assertIn("publication not confirmed", str(err))
                with self.assertRaises(ContractError):
                    session.begin(rows)
                return None

        with ThreadPoolExecutor(max_workers=2) as workers:
            results = list(workers.map(attempt, ("first", "second")))
        self.assertEqual(results.count(None), 1)
        after = self.load()
        self.assertIn(after["prefix"][-1]["id"], results)
        restored = focus_host.resume(**self.opts, **after, publish=self.publisher(after["prefix"]))
        self.assertIsNone(restored.begin(after["prefix"]))

    def test_reopen_on_each_side_of_commit_retains_the_control_once(self):
        rows = [*self.rows, audit.post("edit", "我取消咖啡。", expires_at=3)]
        before = self.load()
        for point in ("rollback", "lost"):
            session = focus_host.resume(**self.opts, **before, publish=self.publisher(rows, fail=point))
            with self.assertRaises(OSError):
                session.begin(rows)
            with self.assertRaises(ContractError):
                session.begin(rows)
            self.assertEqual(self.load() == before, point == "rollback")
        after = self.load()
        self.assertEqual(after["prefix"], rows)
        self.now = 4
        next_rows = [*rows, audit.post("q", "我喝了咖啡。")]
        restored = focus_host.resume(**self.opts, **after, publish=self.publisher(next_rows))
        self.assertIsNone(restored.begin(rows))
        root = restored.begin(next_rows)
        self.assertEqual(restored.snapshot(root)["pco"]["intent_turns"], [])
        self.assertFalse(restored.claim_recall(root))
        self.assertEqual(json.loads(self.load()["checkpoint"])["revisions"], [[0, 1]])


def pair(case, mode):
    """One interruption after the first entry, one after the publication prefix."""
    _, prefix, rows, _, _ = case
    now = 1
    store = Store()
    opts = dict(scope=audit.SCOPE, self_speaker=audit.OWNER, clock=lambda: now)
    hosted = mode == "hosted"

    def recover(previous, length):
        if hosted:
            current = focus_host.resume(**opts, publish=store.save, prefix=rows[:length], **store.options())
        else:
            payload = previous.checkpoint()
            current = focus.FocusSession(**opts, mode="candidate", checkpoint=payload,
                                         checkpoint_sha256=sha256(payload).hexdigest())
        audit.require(current.begin(rows[:length]) is None, "duplicate dispatch")
        return current

    session = (focus_host.create(**opts, publish=store.save) if hosted else
               focus.FocusSession(**opts, mode="candidate"))
    session.begin(rows[:1])
    session = recover(session, 1)
    if mode == "skip":
        now = 2
        root = session.begin(rows)
    else:
        for end in range(2, len(prefix) + 1):
            session.begin(rows[:end])
        now = 2
        session = recover(session, len(prefix))
        for end in range(len(prefix) + 1, len(rows) + 1):
            root = session.begin(rows[:end])
    if session.claim_recall(root):
        session.merge(root, [audit.ref(row) for row in rows
                             if row.get("long_term_intent") and row["speaker"] == audit.OWNER])
    audit.require(not session.claim_recall(root), "duplicate claim")
    audit.require(store.writes == (len(rows) if hosted else 0), "unexpected publications")
    return audit.read(session, root, rows), store.writes


def benchmark():
    from resource import RUSAGE_SELF, getrusage

    def digest(value):
        return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    cases = list(audit.scenarios())
    sources = [Path(path) for path in (__file__, focus_host.__file__, focus.__file__,
                                      focus_host.focus_checkpoint.__file__, audit.__file__)]
    frozen = {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}
    methods = ("skip", "ordered", "hosted")
    for mode in methods:
        pair(cases[0], mode)
    outputs = {mode: {} for mode in methods}
    totals = {mode: Counter() for mode in methods}
    walls = {mode: [] for mode in methods}
    cpu = Counter()
    count = 0
    decode = shadow.analyze_dialogue

    def counted(*args, **kwargs):
        nonlocal count
        count += 1
        return decode(*args, **kwargs)

    with patch.object(shadow, "analyze_dialogue", counted):
        for index, case in enumerate(cases):
            key, _, _, target, keep = case
            group = key.split("/")[0] + ("_retain" if keep else "_exclude")
            for offset in range(len(methods)):
                mode = methods[(offset + index) % len(methods)]
                before = count
                started, start_cpu = perf_counter_ns(), process_time_ns()
                result, writes = pair(case, mode)
                cpu[mode] += process_time_ns() - start_cpu
                walls[mode].append((perf_counter_ns()-started)/1e6)
                outputs[mode][key] = result
                arm = totals[mode]
                arm["decoded"] += count - before
                arm["writes"] += writes
                arm[group] += 1
                for column in ("pco", "pas"):
                    arm[group + "_" + column + "_errors"] += (target in result[column]) != keep
                    arm["lost_fresh_" + column] += "fresh.1" not in result[column]
    audit.require(outputs["ordered"] == outputs["hosted"], "publication changed results")
    audit.require(not any(v for k, v in totals["hosted"].items()
                          if k.endswith("_errors") or k.startswith("lost_fresh_")), "unexpected outcome")
    arms = {}
    for mode in methods:
        values = sorted(walls[mode])
        arms[mode] = dict(totals=totals[mode], outcomes=outputs[mode], cpu_ms=round(cpu[mode]/1e6, 3),
                          scenarios_per_second=round(len(values)*1000/sum(values), 2),
                          wall_ms=[round(values[ceil(q*len(values))-1], 3) for q in (.5, .95, .99)])
    audit.require(frozen == {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}, "code changed")
    return dict(arms=arms, generated=0, cases=len(cases), case_sha256=digest(cases), sources=frozen,
                synthetic=True, peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True, indent=2))
