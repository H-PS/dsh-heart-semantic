"""A pinned reflection reader must replay hidden and withdrawn history, too."""
from hashlib import sha256
import json
from unittest import TestCase

from scripts.replay_reflection_sources import BINDING, RELATIONS, evidence, scenario
from s90_integrated.schema import ContractError
from s90_lanes.reflection import ReflectionSession
from s90_lanes import reflection_recovery as recovery


def project(rows, now=13):
    return ReflectionSession(**BINDING).project(rows, through=len(rows), now_utc=now)


def read(rows, now=13, previous=None, **changes):
    if previous is None:
        previous = recovery.initial(**BINDING, now_utc=0)
    args = dict(BINDING, through=len(rows), now_utc=now, expected_sha256=sha256(previous).hexdigest())
    return recovery.advance(previous, rows, **dict(args, **changes))


class ReflectionRecovery(TestCase):
    def test_same_length_withdrawal_rewrite_rejected_after_restart(self):
        for relation in RELATIONS:
            rows = scenario("memory", "expression", relation)
            raw, retired = read(rows)
            replacement = rows[:12] + [evidence(13, "schedule", "unknown", "unrelated")]
            self.assertNotEqual(project(replacement), retired)
            with self.assertRaises(ContractError):
                read(replacement, previous=raw)

    def test_expiry_ambiguity_then_withdrawal_on_first_view(self):
        rows = scenario("timing", "execution", "derived")
        raw, at12 = read(rows[:12], 12)
        expired, at13 = read(rows[:12], 13, raw)
        self.assertEqual([c["status"] for c in at12["candidates"]], ["supported", "ambiguous"])
        self.assertEqual([c["status"] for c in at13["candidates"]], ["ambiguous", "ambiguous"])
        with self.assertRaises(ContractError):
            read(rows[:12], 12, expired)
        final, view = read(rows, 13, expired)
        self.assertEqual([c["status"] for c in view["candidates"]], ["unknown", "missing"])
        self.assertEqual(read(rows, 13, final), (final, view))
        with self.assertRaises(TypeError):
            view["candidates"].clear()
        with self.assertRaises(ContractError):
            read(rows[:12], 13, final)
        with self.assertRaises(ContractError):
            read(rows[:12], 13, expired, expected_sha256=sha256(final).hexdigest())

    def test_every_prefix_is_equivalent_to_ordered_projection(self):
        for relation in RELATIONS:
            rows = scenario("listening", "execution", relation)
            raw = recovery.initial(**BINDING, now_utc=0)
            for n in range(len(rows)+1):
                raw, current = read(rows[:n], n, raw)
                self.assertEqual(current, project(rows[:n], n))
                self.assertNotIn("experiences", current)
                self.assertNotIn("personality", current)
                self.assertEqual(raw, read(rows[:n], n)[0])

    def test_cross_audience_and_scope_even_before_first_event(self):
        raw = recovery.initial(**BINDING, now_utc=7)
        for field in ("audience", "scope", "agent", "stream"):
            with self.assertRaises(ContractError):
                read([], previous=raw, **{field: "elsewhere"})
        with self.assertRaises(ContractError):
            read([], 6, raw)
        with self.assertRaises(ContractError):
            read([], 7, raw, through=True)

    def test_hidden_ancestor_alteration_and_invalid_tail(self):
        rows = scenario("execution", "expression", "independent")
        raw, _ = read(rows)
        altered = [dict(rows[0], digest="different")] + rows[1:]
        self.assertEqual(project(rows), project(altered))
        with self.assertRaises(ContractError):
            read(altered, previous=raw)
        with self.assertRaises(ContractError):
            read(rows+[None], previous=raw)
        with self.assertRaises(ContractError):
            read(rows, previous=raw, through=14)

    def test_checkpoint_is_canonical_private_metadata(self):
        rows = scenario("execution", "timing", "alias")
        raw, _ = read(rows)
        self.assertEqual(set(json.loads(raw)), {"schema", "through", "as_of_utc", "prefix_sha256"})
        for name in ("receipt", "execution", "observed", "first", "unknown"):
            self.assertNotIn(name.encode(), raw)
        for invalid in (b"null", b"", raw+b" ", b"[]", b"\xff", b"a"*513, b'{"through":true}'):
            with self.assertRaises(ContractError):
                read(rows, previous=invalid)
        with self.assertRaises(ContractError):
            read(rows, previous=raw, expected_sha256=False)

    def test_each_log_row_encoded_once_without_changing_any_checkpoint_byte(self):
        from unittest.mock import patch

        def reference(rows, now):
            def encode(data):
                return json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
            return encode(dict(schema="heart.reflection.checkpoint.v1", through=len(rows), as_of_utc=now,
                               prefix_sha256=sha256(encode([BINDING, rows])).hexdigest()))

        def seen(data):
            if isinstance(data, list):
                return sum(seen(item) for item in data)
            return int(isinstance(data, dict) and "action" in data)

        rows = scenario("expression", "execution", "derived")
        rows[0] = dict(rows[0], digest='🌿,]]"\\')
        for n in range(len(rows)+1):
            for end in {n, len(rows)}:
                previous = reference(rows[:n], n)
                with patch.object(recovery, "_encode", wraps=recovery._encode) as encoder:
                    raw, packet = read(rows[:end], 13, previous)
                self.assertEqual(raw, reference(rows[:end], 13))
                self.assertEqual(packet, project(rows[:end]))
                self.assertEqual(sum(seen(c.args[0]) for c in encoder.call_args_list), end)
