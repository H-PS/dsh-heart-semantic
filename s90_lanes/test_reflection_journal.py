"""Cross-audience ownership and recovery on one interleaved host journal."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.test_reflection_stages import BINDING, StageReflection, trace


def member(who):
    return dict(BINDING, stream="stream-" + who, audience=who)


def local(kind, who):
    return [dict(r, **member(who), root=who + r["root"], subject="object-" + who)
            for r in trace(kind)]


def journal():
    a, b = local("memory", "a"), local("execution", "b")
    return [a[0], b[0], a[1], b[1], b[2]]


def revoke():
    return dict(member("a"), seq=3, at_utc=24, action="withdraw", source=1)


def read(host, rows, who="a", now=40, through=None):
    return host.project(rows, audience=who, through=len(rows) if through is None else through,
                        now_utc=now)


class JournalTests(TestCase):
    def setUp(self):
        from s90_lanes.reflection_journal import provision
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "progress.db"
        self.opts = dict(group="room", members=[member("b"), member("a")])
        self.creation = provision(self.path, **self.opts)

    def host(self, **changes):
        from s90_lanes.reflection_journal import StageJournal
        return StageJournal(self.path, self.creation, **dict(self.opts, **changes))

    def test_every_prefix_returns_only_requester_local_coordinates(self):
        rows = journal() + [revoke()]
        for n in range(len(rows)+1):
            for who in ("a", "b"):
                selected = [r for r in rows[:n] if r["audience"] == who]
                separate = StageReflection(**member(who)).project(selected, through=len(selected), now_utc=40)
                self.assertEqual(read(self.host(), rows[:n], who), separate)
        raw = self.path.read_bytes()
        for value in (b"object-b", b"stream-a", b"actual", b"expected", b"stored_fact"):
            self.assertNotIn(value, raw)

    def test_retired_private_source_stays_reserved_across_audiences(self):
        rows = journal() + [revoke()]
        read(self.host(), rows)
        rows.append(dict(rows[3], seq=4, at_utc=25, root=rows[0]["root"]))
        with self.assertRaises(ContractError):
            read(self.host(), rows, "b")
        with self.assertRaises(ContractError):
            read(self.host(), journal())

    def test_incomplete_delivery_persists_withdrawal_before_retry(self):
        old = journal()
        read(self.host(), old)
        rows = old + [revoke()]
        with self.assertRaises(ContractError):
            read(self.host(), rows, through=7)
        with self.assertRaises(ContractError):
            read(self.host(), old)
        final = rows + [dict(rows[1], seq=4, at_utc=25)]
        with self.assertRaises(ContractError):
            read(self.host(), old+[dict(rows[0], seq=3, at_utc=24), final[-1]])
        self.assertEqual(read(self.host(), final)["comparisons"][0]["status"], "missing")

    def test_undo_during_replay_prevents_late_delivery(self):
        from s90_lanes import reflection_journal as module
        project = module._project_group
        old = journal()

        def later(*args, **kwargs):
            prior = project(*args, **kwargs)
            with patch.object(module, "_project_group", project):
                read(self.host(), old + [revoke()], "b")
            return prior

        with patch.object(module, "_project_group", later), self.assertRaises(ContractError):
            read(self.host(), old)

    def test_tail_on_conflicting_subject_cannot_rebind_local_withdrawal(self):
        old = journal()
        read(self.host(), old)
        changed = [dict(old[0], root="other"), *old[1:], revoke()]
        with self.assertRaises(ContractError):
            read(self.host(), changed)
        with self.assertRaises(ContractError):
            read(self.host(), old+[revoke()])

    def test_independent_withdrawal_cannot_be_overwritten_after_peer_rewrite(self):
        old = journal()
        read(self.host(), old)
        changed = [old[0], dict(old[1], root="other"), *old[2:], revoke()]
        with self.assertRaises(ContractError):
            read(self.host(), changed)
        with self.assertRaises(ContractError):
            read(self.host(), old + [dict(old[0], seq=3, at_utc=24)])
        self.assertEqual(read(self.host(), old + [revoke()])["comparisons"][0]["status"], "missing")

    def test_old_and_new_owner_of_modified_position_both_lose_unsettled_tail(self):
        old = journal()
        read(self.host(), old)
        changed = [dict(old[0], **member("b")), *old[1:], revoke()]
        with self.assertRaises(ContractError):
            read(self.host(), changed)
        with self.assertRaises(ContractError):
            read(self.host(), old+[revoke()])

    def test_cross_audience_reordering_stays_invalid_with_matching_local_logs(self):
        rows = journal()
        packet = read(self.host(), rows)
        with self.assertRaises(ContractError):
            read(self.host(), [rows[1], rows[0], *rows[2:]])
        self.assertEqual(read(self.host(), rows), packet)

    def test_corrupt_replays_with_no_new_position_do_not_destroy_the_original(self):
        rows = journal() + [revoke()]
        current = read(self.host(), rows, now=41)
        for item in ({}, None, dict(rows[0], audience="outsider"), dict(rows[0], value=None),
                     dict(rows[0], value=10**5000), dict(rows[0], value="\ud800")):
            for retry in ([item], [item, *rows[1:]]):
                with self.subTest(length=len(retry)):
                    with self.assertRaises(ContractError):
                        read(self.host(), retry, now=41)
                    self.assertEqual(read(self.host(), rows, now=41), current)

    def test_corrupt_short_replica_retains_higher_clock_and_announced_length(self):
        rows = journal()
        read(self.host(), rows)
        with self.assertRaises(ContractError):
            read(self.host(), [{}], through=6, now=43)
        with self.assertRaises(ContractError):
            read(self.host(), rows, now=43)
        final = rows + [revoke()]
        with self.assertRaises(ContractError):
            read(self.host(), final, now=42)
        self.assertEqual(read(self.host(), final, now=43)["comparisons"][0]["status"], "missing")

    def test_corrupt_prefix_with_unowned_new_tail_is_still_terminal(self):
        rows = journal()
        read(self.host(), rows)
        with self.assertRaises(ContractError):
            read(self.host(), [{}, *rows[1:], revoke()])
        with self.assertRaises(ContractError):
            read(self.host(), rows + [revoke()])

    def test_unauthorized_reader_or_wrong_roster_cannot_poison_progress(self):
        from s90_lanes.reflection_journal import StageJournal
        rows = journal()
        expected = read(self.host(), rows)
        for host, who in ((self.host(), "visitor"), (self.host(), False),
                          (self.host(group="other"), "a"),
                          (StageJournal(self.path, "other", **self.opts), "a"),
                          (self.host(members=[member("b"), dict(member("a"), stream="else")]), "a")):
            with self.assertRaises(ContractError):
                read(host, rows + [revoke()], who, now=54)
        for invalid in ([member("a")] * 2, [member("a"), dict(member("b"), scope="new")],
                        [member("a"), dict(member("b"), stream="stream-a")]):
            with self.assertRaises(ContractError):
                self.host(members=invalid)
        self.assertEqual(read(self.host(members=[member("a"), member("b")]), rows), expected)

    def test_earlier_clock_cannot_revive_expired_peer_or_hide_revision(self):
        rows = journal()
        rows[3]["expires_utc"] = 41
        self.assertEqual(read(self.host(), rows, "b")["comparisons"][0]["status"], "mismatch")
        read(self.host(), rows, now=41)
        with self.assertRaises(ContractError):
            read(self.host(), rows, "b")
        self.assertEqual(read(self.host(), rows, "b", now=41)["comparisons"][0]["status"], "missing")
        revised = rows + [dict(member("a"), action="revise", seq=3, at_utc=26,
                               subject="object-a", version=2)]
        with self.assertRaises(ContractError):
            read(self.host(), revised, now=40)
        with self.assertRaises(ContractError):
            read(self.host(), rows, now=41)
        self.assertFalse(read(self.host(), revised, now=41)["comparisons"])

    def test_altered_state_and_lost_store_are_not_reinitialized(self):
        from contextlib import closing
        from sqlite3 import connect
        from s90_lanes.reflection_journal import provision
        rows = journal() + [revoke()]
        read(self.host(), rows)
        with self.assertRaises(FileExistsError):
            provision(self.path, **self.opts)
        with closing(connect(self.path)) as db:
            db.execute("UPDATE review SET positions=substr(positions,1,length(positions)-33), announced=5")
            db.commit()
        with self.assertRaises(ContractError):
            read(self.host(), rows[:-1])
        self.path.unlink()
        with self.assertRaises(ContractError):
            read(self.host(), rows)
        self.assertFalse(self.path.exists())

    def test_full_journal_cannot_drop_new_control_after_capacity(self):
        rows = journal()
        rows.extend(dict(rows[0], seq=n, at_utc=24) for n in range(3, 254))
        self.assertEqual(len(rows), 256)
        self.assertEqual(read(self.host(), rows)["comparisons"][0]["status"], "mismatch")
        with self.assertRaises(ContractError):
            read(self.host(), rows+[dict(revoke(), seq=254)])
        with self.assertRaises(ContractError):
            read(self.host(), rows)
