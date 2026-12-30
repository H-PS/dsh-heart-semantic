"""Current candidate regression, separate from the original 1.4.0 release pin."""
from collections import Counter
from hashlib import sha256
from unittest import TestCase

from scripts import research_support16 as replay
from s90_lanes.eval.dataset import DATA, read_rows


class CurrentSlots(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows("dev")
        cls.old = [replay.competition_only(r["turns"]) for r in cls.rows]
        cls.live = [replay.analyze_dialogue(r["turns"], {"mode": "candidate"}) for r in cls.rows]

    def test_version_and_nonempty_miss_accounting(self):
        self.assertEqual(sha256((DATA / "dev/rows.jsonl").read_bytes()).hexdigest(),
                         "e3eae4c6eee5803fb1cdbdc7fa255bc7958d272e9a9406e24647f89d511f6c72")
        for result in self.old + self.live:
            replay.check_route(result)
            self.assertEqual(result["engine_version"], "s90-engine/1.12.0")
            self.assertEqual(result["diagnostics"]["segment_decoder"], "rank:segment-empty")
        study = replay.inspect(self.rows, self.old, self.live)
        missed = sum(study["old_not_selected"].values()), study["total"]["roles"]
        self.assertEqual(missed, (122, 91))
        self.assertEqual(missed, tuple(replay.summary(self.rows, out)["role_misses"]["not_selected"]
                                       for out in (self.old, self.live)))
        self.assertEqual(sum(replay.events(a) != replay.events(b)
                             for a, b in zip(self.old, self.live, strict=True)), 12)

    def test_modified_pool_evidence_and_selected_arguments(self):
        caught = Counter()
        for row, old, live in zip(self.rows, self.old, self.live, strict=True):
            def reject(reason, **changed):
                with self.assertRaisesRegex(RuntimeError, reason):
                    replay.inspect([row], [old], [dict(live, **changed)])
                caught[reason] += 1

            candidates = live["candidates"]
            if candidates:
                reject("predicate pool drift", candidates=candidates[:-1])
                first = dict(candidates[0], evidence=sorted(set(candidates[0]["evidence"]) ^ {"rank:segment"}))
                reject("segment evidence mismatch", candidates=[first, *candidates[1:]])
            events = list(live["events"])
            for index, event in enumerate(events):
                if event["arguments"]:
                    events[index] = dict(event, arguments=event["arguments"][:-1])
                    reject("live role replay mismatch", events=events)
                    break
        self.assertEqual(caught, {"predicate pool drift": 76, "segment evidence mismatch": 76,
                                  "live role replay mismatch": 75})

    def test_each_dialogue_preserves_the_two_miss_counts(self):
        import json
        from scripts import audit_slots_pin16 as audit
        pairs = []
        for row, old, live in zip(self.rows, self.old, self.live, strict=True):
            study = replay.inspect([row], [old], [live])
            pairs.append((sum(study["old_not_selected"].values()), study["total"]["roles"]))
        self.assertEqual(audit.reconcile(self.rows, self.old, self.live, pairs), [122, 91])
        self.assertEqual(sha256(json.dumps(pairs).encode()).hexdigest(),
                         "e9ac6e8babb445be828c77dcd4de076d1561e9aba64cd91a114178c0e0deeec6")
        for arm in (0, 1):
            shifted = list(map(list, pairs))
            i = next(i for i, pair in enumerate(pairs) if pair[arm])
            shifted[i][arm] -= 1
            shifted[i-1][arm] += 1
            with self.assertRaisesRegex(ValueError, "row attribution drift"):
                audit.reconcile(self.rows, self.old, self.live, list(map(tuple, shifted)))


class SlotManifest(TestCase):
    def test_stale_active_suite_cannot_issue_a_current_replay(self):
        from unittest.mock import patch
        from scripts import audit_slots_pin16 as audit
        with patch("checks.s90_suite.current", side_effect=ValueError("stale suite")):
            with self.assertRaisesRegex(ValueError, "stale suite"):
                audit.measure()
