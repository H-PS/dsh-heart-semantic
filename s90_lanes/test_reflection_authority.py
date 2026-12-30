"""A private reader must never reconstruct the writer's progress from its replica."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import reflection_authority as authority
from s90_lanes.reflection_index import IndexedReflection
from s90_lanes.test_reflection_lineage import contradiction, direct, event
from s90_lanes.test_reflection_stages import BINDING, PAIRS


class AuthorityTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "review.db"
        self.creation = authority.provision(self.path, **BINDING)

    def host(self, **changes):
        return authority.LineageAuthority(self.path, self.creation, **dict(BINDING, **changes))

    def announce(self, rows, now=40, through=None):
        self.host().announce(rows, through=len(rows) if through is None else through, now_utc=now)

    def read(self, rows, now=40, audience="owner"):
        return self.host().project(rows, audience=audience, now_utc=now)

    def test_equal_length_cannot_erase_a_parent(self):
        rows = direct()
        rows[1]["parents"] = (1,)
        self.announce(rows)
        with self.assertRaises(ContractError):
            self.read(direct())
        self.assertEqual(self.read(rows)["comparisons"][0]["status"], "ambiguous")

    def test_withdrawal_blocks_reopened_prefix_and_restores_direct_pair(self):
        rows = contradiction()
        self.announce(rows)
        self.assertEqual(self.read(rows)["comparisons"][0]["status"], "disputed")
        final = rows + [event(6, "withdraw", source=3)]
        self.announce(final)
        with self.assertRaises(ContractError):
            self.read(rows)
        self.assertEqual(self.read(final)["comparisons"][0]["status"], "mismatch")

    def test_reader_cannot_announce_a_new_position(self):
        rows = direct()
        with self.assertRaises(ContractError):
            self.read(rows)
        self.assertEqual(self.read([])["through"], 0)
        self.announce(rows)
        self.assertEqual(self.read(rows)["through"], 2)

    def test_gap_binds_the_partial_tail_and_accepts_only_its_completion(self):
        rows = contradiction()
        with self.assertRaises(ContractError):
            self.announce(rows, through=6)
        with self.assertRaises(ContractError):
            self.read(rows)
        with self.assertRaises(ContractError):
            self.announce(rows[:-1] + [dict(rows[-1], parents=())])
        final = rows + [event(6, "revise", subject="other", version=2)]
        with self.assertRaises(ContractError):
            self.read(final)
        self.announce(final)
        self.assertEqual(self.read(final)["comparisons"][0]["observations"], [1, 2])

    def test_writer_update_during_comparison_invalidates_return(self):
        rows = contradiction()
        self.announce(rows)
        current = self.host()
        validate = current._validate

        def later(*args):
            result = validate(*args)
            self.announce(rows + [event(6, "withdraw", source=3)])
            return result

        with patch.object(current, "_validate", later), self.assertRaises(ContractError):
            current.project(rows, now_utc=40, audience="owner")

    def test_rejected_replica_advances_time_without_claiming_any_position(self):
        rows = contradiction()
        rows[2]["expires_utc"] = 42
        self.announce(rows)
        with self.assertRaises(ContractError):
            self.read([], 42)
        with self.assertRaises(ContractError):
            self.read(rows, 41)
        self.assertEqual(self.read(rows, 42)["comparisons"][0]["observations"], [1, 2])

    def test_unrelated_reader_or_binding_cannot_poison_the_clock(self):
        rows = direct()
        self.announce(rows)
        with self.assertRaises(ContractError):
            self.read(rows, now=99, audience="other")
        with self.assertRaises(ContractError):
            self.host(stream="other").announce([], through=42, now_utc=99)
        with self.assertRaises(ContractError):
            authority.LineageAuthority(self.path, "other", **BINDING).project(
                rows, now_utc=99, audience="owner")
        self.assertEqual(self.read(rows)["through"], len(rows))

    def test_parent_list_alias_and_bool_are_rejected_before_comparing_bytes(self):
        rows = direct()
        rows[-1]["parents"] = (1,)
        self.announce(rows)
        for parents in ([1], (True,), (1.0,), None, (1, 1)):
            with self.subTest(parents=parents), self.assertRaises(ContractError):
                self.read([rows[0], dict(rows[1], parents=parents)])
        self.assertEqual(self.read(rows)["comparisons"][0]["sources"], [])

    def test_terminal_conflict_cannot_rebind_a_new_control(self):
        rows = direct()
        self.announce(rows)
        changed = [dict(rows[0], root="new"), rows[1], event(3, "withdraw", source=1)]
        with self.assertRaises(ContractError):
            self.announce(changed)
        with self.assertRaises(ContractError):
            self.read(rows)
        with self.assertRaises(ContractError):
            self.announce(rows + [changed[2]])

    def test_failed_announcement_preserves_longer_tail_even_on_clock_regression(self):
        rows = direct()
        self.announce(rows)
        final = rows + [event(3, "withdraw", source=1)]
        with self.assertRaises(ContractError):
            self.announce(final, now=39)
        with self.assertRaises(ContractError):
            self.read(rows)
        self.assertEqual(self.read(final)["through"], 3)

    def test_truncated_delivery_cannot_lower_a_higher_announcement(self):
        rows = contradiction()
        self.announce(rows)
        with self.assertRaises(ContractError):
            self.announce(rows[:2], through=6, now=44)
        with self.assertRaises(ContractError):
            self.announce(rows, now=44)
        with self.assertRaises(ContractError):
            self.read(rows, now=45)
        final = rows + [event(6, "withdraw", source=3)]
        self.announce(final, now=45)
        self.assertEqual(self.read(final, now=45)["through"], 6)

    def test_overflow_is_durable_and_cannot_wrap_to_the_previous_prefix(self):
        rows = direct()
        self.announce(rows)
        with self.assertRaises(ContractError):
            self.announce(rows, through=257)
        with self.assertRaises(ContractError):
            self.read(rows)

    def test_lost_or_damaged_store_is_never_recreated(self):
        rows = direct()
        self.announce(rows)
        with self.assertRaises(FileExistsError):
            authority.provision(self.path, **BINDING)
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE authority SET announced=5")
        db.close()
        with self.assertRaises(ContractError):
            self.read(rows)
        self.path.unlink()
        with self.assertRaises(ContractError):
            self.announce(rows)
        self.assertFalse(self.path.exists())

    def test_six_stages_allow_duplicate_delivery_without_leaking_content(self):
        rows = []
        for stage in PAIRS:
            for r in direct(stage):
                n = len(rows) + 1
                rows.append(dict(r, seq=n, at_utc=20+n))
            for _ in range(2):
                self.announce(rows)
                self.assertEqual(self.read(rows), IndexedReflection(**BINDING).project(
                    rows, through=len(rows), now_utc=40))
        raw = self.path.read_bytes()
        for r in rows:
            self.assertNotIn(r["root"].encode(), raw)

    def test_writer_counts_and_validates_a_single_snapshot(self):
        rows = direct()
        self.announce(rows)
        source = rows + [event(3, "withdraw", source=1)]
        host = self.host()
        validate = host._validate

        def truncate_caller(*args):
            source.pop()
            return validate(*args)

        with patch.object(host, "_validate", truncate_caller):
            host.announce(source, through=3, now_utc=40)
        final = rows + [event(3, "withdraw", source=1)]
        self.assertEqual(self.read(final)["through"], 3)

    def test_no_late_replay_after_clock_advance(self):
        rows = direct()
        self.announce(rows)
        current = self.host()
        validate = current._validate

        def expire(*args):
            result = validate(*args)
            self.read(rows, 45)
            return result

        with patch.object(current, "_validate", expire), self.assertRaises(ContractError):
            current.project(rows, now_utc=40, audience="owner")
