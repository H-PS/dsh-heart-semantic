"""Independent expectations for local draft snapshots at a process boundary."""
from copy import deepcopy
from unittest import TestCase

from scripts import replay_tool20_process as replay


class ForkEvidence(TestCase):
    def test_both_unsettled_states_preserve_only_existing_effects(self):
        rows = replay.panel()
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["before"]["version"] for r in rows], [1, 1, 1, 2, 2, 1])
        self.assertEqual([r["after"]["version"] for r in rows], [2, 2, 1, 2, 2, 1])
        self.assertEqual([r["audit"] for r in rows[2:4]], ["unknown", "unknown"])
        self.assertEqual(sum(len(r["rejected"]) for r in rows), 53)
        self.assertEqual(sum(len(r["fresh_denied"]) for r in rows), 17)
        replay.check_panel(rows)
        for change in (lambda v: v.pop(), lambda v: v.reverse(), lambda v: v[1]["rejected"].pop(),
                       lambda v: v[2]["after"].update(version=2), lambda v: v[3].update(audit="verified_local"),
                       lambda v: v[1].update(inherited_opens=False), lambda v: v[3].update(inherited_calls=1),
                       lambda v: v[4]["fresh_denied"].pop(), lambda v: v[5].update(parent_calls=0)):
            edited = deepcopy(rows)
            change(edited)
            with self.assertRaises(ValueError):
                replay.check_panel(edited)

    def test_resource_and_seed_integrity(self):
        costs = dict(seed=0, samples=100, effects=100, store_bytes=1024, peak_rss_kib=2048,
                     pairs_per_second=2.5, provision_to_first_ms=1.5,
                     edit_wall_ms=[1, 2, 3], edit_cpu_ms=[1, 2, 3], redelivery_wall_ms=[1, 1, 2])
        replay.check_resources(costs, 0)
        for bad in (dict(seed=False), dict(seed=37), dict(effects=99), dict(samples=100.0),
                    dict(edit_cpu_ms=[1, 2]), dict(edit_wall_ms=[3, 2, 1]), dict(peak_rss_kib=True),
                    dict(redelivery_wall_ms=[1, 1, 0]), dict(pairs_per_second=float("inf"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.check_resources(dict(costs, **bad), 0)

    def test_parent_and_reopened_controls(self):
        rows = replay.panel(smoke=True)
        self.assertEqual([r["phase"] for r in rows], ["preview", "confirmed"])
        for row in rows:
            self.assertEqual(row["audit"], row["phase"])
            self.assertEqual(row["inherited_opens"], 0)
            self.assertEqual(row["inherited_calls"], 0)
            self.assertEqual(row["parent_calls"], 1)
            self.assertEqual(row["before"]["version"], 1)
            self.assertEqual(row["after"]["operations"], ["first"])
            self.assertEqual(row["after"]["statuses"], {"first": "verified_local"})
            self.assertIn("simulate", row["rejected"])
            self.assertEqual("execute" in row["rejected"], row["phase"] == "confirmed")
            self.assertEqual(row["fresh_denied"], ["read", "confirm"] +
                             (["execute"] if row["phase"] == "confirmed" else []))
