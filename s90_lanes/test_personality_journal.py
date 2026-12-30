"""Compare both host journal paths with canonical v1 bytes."""
from copy import deepcopy
from itertools import product
from unittest import TestCase
from unittest.mock import patch

from s90_lanes import personality_epoch as epoch
from s90_lanes.personality import _encode


class JournalTests(TestCase):
    def test_equal_scalars_can_change_canonical_bytes(self):
        for old, new in ((True, 1), (0, False), (1, 1.0), (0.0, -0.0)):
            snapshot = ([], [], [{"revision": old}])
            current = ([], [], [{"revision": new}])
            self.assertEqual(current, snapshot)
            self.assertNotEqual(_encode(current), _encode(snapshot))
            self.assertFalse(epoch._same_journals(current, snapshot, _encode(snapshot)))

    def test_three_journals_follow_canonical_bytes_for_rebuilt_or_nested_rows(self):
        values = (None, True, False, 0, 1, 1.0, 0.0, -0.0, "", "“🙂", ("1", 2), ["1", 2])
        for table, old, new in product(range(3), values, values):
            snapshot = ([], [], [])
            snapshot[table].append({"value": old, "stable": 3})
            before = _encode(snapshot)
            current = deepcopy(snapshot)
            current[table][0]["value"] = new
            self.assertIs(epoch._same_journals(current, snapshot, before), _encode(current) == before)
            current[table][0] = dict(reversed(current[table][0].items()))
            self.assertIs(epoch._same_journals(current, snapshot, before), _encode(current) == before)

    def test_late_tail_and_order_at_capacity(self):
        current = tuple([{"ordinal": i, "text": "🙂" * 1024} for i in range(256)] for _ in range(3))
        snapshot = tuple([row.copy() for row in rows] for rows in current)
        before = _encode(snapshot)
        with patch.object(epoch, "_encode", side_effect=AssertionError("unexpected serialization")):
            self.assertTrue(epoch._same_journals(current, snapshot, before))
        for rows in current:
            rows[-2], rows[-1] = rows[-1], rows[-2]
            self.assertFalse(epoch._same_journals(current, snapshot, before))
            rows[-2], rows[-1] = rows[-1], rows[-2]
            last = rows.pop()
            self.assertFalse(epoch._same_journals(current, snapshot, before))
            rows.append(last)
            self.assertTrue(epoch._same_journals(current, snapshot, before))

    def test_nested_alias_requires_reading_the_current_bytes(self):
        # Mutable contents may never be certified by object identity.
        for value in (["a", 1], {"version": 1}):
            current = ([{"dependency": value}], [], [])
            snapshot = ([current[0][0].copy()], [], [])
            before = _encode(snapshot)
            if type(value) is list:
                value[1] = 2
            else:
                value["version"] = 2
            self.assertFalse(epoch._same_journals(current, snapshot, before))
