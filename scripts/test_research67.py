"""Regression tests for the read-only subject conflict experiment."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from scripts import research67 as r


class SubjectCompetition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = r.probe.corpus()[8]
        cls.turns = cls.row.turns()
        cls.out = r.infer(cls.turns)
        cls.p = (1, 17, 18)

    def test_local_competition_keeps_all_roles_and_original(self):
        before = r.probe.digest(self.out)
        frame = r.index(self.out)
        expected = frozenset({("actor", (1, 12, 13)), ("location", (1, 15, 17)),
                              ("theme", (1, 19, 21))})
        for arm in r.ARMS:
            self.assertEqual(r.project(self.turns, frame, arm)[self.p], expected)
        self.assertEqual(r.probe.digest(self.out), before)
        self.assertFalse(frame[0][self.p]["memory_eligible"])
        with self.assertRaises(ValueError):
            r.project(self.turns, frame, "unknown")

    def test_utf16_and_context(self):
        self.assertEqual(r.clause(self.turns[1]["text"], self.p), (12, 21))
        self.assertEqual(r.clause("我走了。🧩我到了", (0, 7, 8)), (4, 9))
        with self.assertRaises(UnicodeDecodeError):
            r.clause("🧩我到了", (0, 1, 2))

    def test_fixed_and_reselect_differ(self):
        row = r.probe.corpus()[18]
        frame = r.index(r.infer(row.turns()))
        target = (19, 16, 17)
        self.assertNotIn(target, r.project(row.turns(), frame, "fixed"))
        for arm in ("guard", "reselect"):
            self.assertEqual(r.project(row.turns(), frame, arm)[target],
                             {("actor", (19, 13, 14)), ("theme", (19, 11, 13))})

    def test_rejections(self):
        events, opts, preds, ties = r.index(self.out)
        e = events[self.p]
        for field, value in (("negated", True), ("quoted", True), ("hypothetical", True),
                             ("revision_provenance", {"confirmed": False}),
                             ("source_span", [1, 0, 2]), ("source", "reported"),
                             ("memory_eligible", True), ("unresolved", False)):
            self.assertFalse(r.eligible_for_probe(dict(e, **{field: value})))
        for bad in (["time"], [], ["actor", "theme"], ["experiencer"]):
            self.assertIsNone(r.inspect_frame(self.turns, e, opts[self.p], preds[self.p], bad,
                                              "reselect"))
        # An absent rival or a high-confidence cross-turn rival must stop the experiment.
        for options in (opts[self.p][1:],
                        [*opts[self.p], dict(opts[self.p][0], span=[0, 0, 1])]):
            self.assertIsNone(r.inspect_frame(self.turns, e, options, preds[self.p],
                                              ties[self.p], "reselect"))

    def test_malformed_pools(self):
        for field in ("argument_candidates", "candidates", "events"):
            with self.assertRaises(ValueError):
                r.index(dict(self.out, **{field: [*self.out[field], self.out[field][0]]}))
        with self.assertRaises(ValueError):
            r.index(dict(self.out, candidates=[]))

    def test_empty_slots_do_not_modify_the_shared_pool(self):
        pools = r.defaultdict(list)
        frame = ({self.p: self.out["events"][0]}, pools, {self.p: {}}, {})
        for arm in r.ARMS:
            r.project(self.turns, frame, arm)
        self.assertFalse(pools)
        with self.assertRaises(ValueError):
            r.project(self.turns, ({}, {}, {}, {}), "unknown")

    def test_mutation_by_an_arm_is_detected_on_development(self):
        row = {"turns": self.row.turns(), "gold": {"events": []}}
        def mutate(turns, frame, arm):
            frame[0][self.p]["unresolved"] = False
            return {}
        with patch.object(r, "inputs", return_value=([], [], [row])), \
                patch.object(r, "project", side_effect=mutate), \
                self.assertRaisesRegex(ValueError, "projection mutated"):
            r.experiment()

    def test_mutation_and_degraded_route(self):
        def mutate(turns, options):
            turns[0]["text"] += "。"
            return self.out
        with patch.object(r, "analyze_dialogue", mutate), self.assertRaisesRegex(ValueError, "mutated"):
            r.infer(self.row.turns())
        with patch.object(r, "analyze_dialogue", return_value=dict(self.out, engine_version="other")):
            with self.assertRaisesRegex(ValueError, "wrong version"):
                r.infer(self.row.turns())

    def test_separate_counters_and_archive_drift(self):
        base = r.probe.project(self.row, self.out, 1)
        def run(turns):
            frame = r.index(self.out)
            return self.out, frame, {a: r.project(turns, frame, a) for a in r.ARMS}
        c = r.diagnose([self.row], [base], run)["counts"]
        self.assertEqual(c["positive/asserted"], 1)
        self.assertEqual(c["positive/uncertain_asserted"], 1)
        with self.assertRaisesRegex(ValueError, "baseline drift"):
            r.diagnose([self.row], [dict(base, eligible=[])], run)

    def test_recount_preserves_the_original(self):
        data = json.loads(r.REPORT.read_bytes())
        current = deepcopy(data)
        current["public"]["counts"].update({"positive/asserted": 15,
                                             "positive/uncertain_asserted": 27,
                                             "negative/uncertain_asserted": 0})
        r.verify(current)
        current["cpu"]["guard"]["calls"] -= 1
        with self.assertRaisesRegex(ValueError, "timing"):
            r.verify(current)
        current["public"]["counts"]["positive/asserted"] += 1
        with self.assertRaisesRegex(ValueError, "disagreement"):
            r.verify(current)
        self.assertEqual(r.probe.digest(data), r.PRIOR)


if __name__ == "__main__":
    unittest.main()
