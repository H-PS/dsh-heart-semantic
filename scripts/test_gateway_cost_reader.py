"""Exercise a strict Node receiver against the exact producer bytes."""
import json
from pathlib import Path
import subprocess
from unittest import TestCase


def wire(packet):
    return json.dumps(packet, separators=(",", ":"), sort_keys=True)


def sample():
    return dict(operation="op", as_of_utc=40, through=1, calls=2, status="degraded",
                schema="heart.gateway.cost.decimal.v1", unresolved=0,
                known_partial=str(2**53 + 1), cost_status="known", cost_units=str(2**53 + 1),
                costs=[dict(position=2, provider="one", source="receipt", cost_units="3",
                            version=str(2**55 + 1)),
                       dict(position=4, provider="two", source="invoice", version="2",
                            cost_units=str(2**53 - 2))])


def read(*packets):
    batch = [[p if type(p) is str else wire(p), "op", 1, 40] for p in packets]
    path = Path(__file__).with_name("check_gateway_cost.cjs")
    return json.loads(subprocess.check_output(["node", str(path)],
                                             input=json.dumps(batch).encode(), timeout=15))["rows"]


class ReaderTests(TestCase):
    def test_large_values_and_skipped_positions_are_exact(self):
        packet = sample()
        self.assertEqual(read(packet), [packet])

    def test_amount_and_version_types_are_mandatory(self):
        p = sample()
        bad = [dict(p, known_partial=v) for v in (None, 0, True, "01", "1e3", " 3", "-1")]
        for version in ("0", 1, "01", None, "1.0", "1\n"):
            bad.append(dict(p, costs=[dict(p["costs"][0], version=version), p["costs"][1]]))
        self.assertEqual(read(*bad), [None]*len(bad))

    def test_unknown_zero_and_unresolved_are_distinct(self):
        p = dict(sample(), calls=0, costs=[], status="rejected", known_partial="0",
                 cost_status="unknown", cost_units=None)
        item = dict(position=1, provider="first", version="1", source="receipt", cost_units="0")
        zero = dict(p, calls=1, costs=[item], status="completed", cost_status="known", cost_units="0")
        waiting = dict(p, calls=1, status="unknown", unresolved=1,
                       costs=[dict(item, source="unknown", cost_units=None)])
        self.assertEqual(read(p, zero, waiting), [p, zero, waiting])
        self.assertEqual(read(dict(p, cost_status="known", cost_units="0"),
                              dict(waiting, cost_status="known", cost_units="0"),
                              dict(zero, cost_status="unknown", cost_units=None)), [None]*3)

    def test_duplicate_fields_and_misbound_replies_are_denied(self):
        p = sample()
        raw = wire(p)
        bad = [raw.replace('"calls":2', '"calls":1,"calls":2'),
               raw.replace('"version":"2"', '"version":"1","version":"2"'),
               raw+"\n", "null", "{", "[]", dict(p, operation="other"), dict(p, through=0),
               dict(p, as_of_utc=39), dict(p, schema="unknown"), dict(p, field="extra")]
        self.assertEqual(read(*bad), [None]*len(bad))

    def test_inconsistent_call_or_price_is_never_returned(self):
        p = sample()
        a, b = p["costs"]
        bad = [dict(p, calls=False), dict(p, calls=1), dict(p, status="rejected"),
               dict(p, cost_units="0"), dict(p, cost_units="0", known_partial="0"),
               dict(p, costs=[b, a]), dict(p, unresolved=1)]
        for change in (dict(position=2), dict(provider="one"), dict(cost_units="0"),
                       dict(source="unknown"), dict(extra=1), dict(version=2)):
            bad.append(dict(p, costs=[a, dict(b, **change)]))
        self.assertEqual(read(*bad), [None]*len(bad))


class ConsumerReplayTests(TestCase):
    def test_real_export_smoke_and_order_invariance(self):
        from scripts import replay_gateway_cost_reader as replay
        from scripts import paired_projection as paired
        one, timings = replay.measure(11, True, False)
        two, other = replay.measure(47, True, True)
        self.assertEqual(one, two)
        for data in timings, other:
            paired.verify_samples(data, replay.samples(True))
        self.assertGreater(one["allowed"], 0)
        self.assertGreater(one["denied"], 0)
        self.assertEqual(one["invalid_accepted"], 0)
        self.assertEqual(one["parent_invalid_accepted"], one["variants"])
        self.assertGreaterEqual(one["variants"], 10 * one["allowed"])

    def test_checker_rejects_changed_output_and_false_denial(self):
        from scripts import replay_gateway_cost_reader as replay
        p = sample()
        for actual in (None, dict(p, cost_units="0"), dict(p, calls=True)):
            with self.assertRaises(ValueError):
                replay.verify(p, actual)
        with self.assertRaises(ValueError):
            replay.verify(None, p)
