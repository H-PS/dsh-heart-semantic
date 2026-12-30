from copy import deepcopy
from unittest import TestCase

from scripts import replay_pinned_draft as replay


class WatermarkComparison(TestCase):
    def test_four_calibrations_require_more_than_current_version(self):
        rows = replay.panel(True)
        self.assertEqual([r["phase"] for r in rows], ["cancel", "revoke", "expiry", "verified"])
        self.assertEqual([sum(r[a] for r in rows) for a in replay.ARMS], [4, 3, 0])

    def test_version_guard_misses_claimed_and_blocks_written(self):
        rows = replay.panel(False)
        self.assertEqual([r["version"] for r in rows], [1, 1, 1, 2, 1, 2])
        self.assertEqual([sum(r[a] for r in rows) for a in replay.ARMS], [6, 4, 0])

    def test_independent_process_cuts_respect_the_pair(self):
        controls = replay.cuts()
        self.assertEqual([r["initial"] for r in controls], ["confirmed", "unknown", "unknown", "unknown"])
        self.assertEqual([r["version"] for r in controls], [1, 1, 1, 2])
        self.assertEqual([r["terminal"] for r in controls], ["cancelled"]*3+["verified_local"])

    def test_scope_resource_and_count_corruption_refused(self):
        sample = dict(seed=0, samples=100, effects=100, store_bytes=123, peak_rss_kib=100,
                      pairs_per_second=1, provision_to_first_ms=1, edit_cpu_ms=[1, 2, 3],
                      edit_wall_ms=[2, 3, 4], redelivery_wall_ms=[1, 1, 1])
        evidence = dict(rows=replay.panel(True), cuts=[])
        doc = dict(replay.SCOPE, inputs=replay.inputs(), source_commit="a"*40, runs=[
            dict(seed=s, elapsed_ms=500, evidence=evidence,
                 times={arm: dict(sample, seed=s, keeper_bytes=10 if arm == "pinned" else 0)
                        for arm in ("plain", "pinned")}) for s in replay.SEEDS])
        replay.verify(doc, evidence)
        for alter in (lambda d: d.update(external_calls=False), lambda d: d.update(host="PASS"),
                      lambda d: d["runs"][0]["evidence"]["rows"][0].update(pinned=False),
                      lambda d: d["runs"][1]["times"]["pinned"].update(keeper_bytes=0),
                      lambda d: d["runs"][2].update(elapsed_ms=0),
                      lambda d: d["runs"][1]["times"]["plain"].update(effects=99)):
            changed = deepcopy(doc)
            alter(changed)
            with self.assertRaises(ValueError):
                replay.verify(changed, evidence)
