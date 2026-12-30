from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from baselines.s89_b import engine, lattice, memory
from scripts.m2_frames import (Competition, Frame, branch, collect, fit_frames,
                               joint_replay, supervise, training_rows)
from scripts.m2_frozen import Triggers, freeze, inputs, replay
from scripts.m2_predicate import Predicate, fit
from scripts.supply93 import SparseHead
from scripts.test_m2_frozen import cut


class FrameTests(TestCase):
    def test_maximal_exact_and_null_labels(self):
        p, q = (1, 2, 3), (1, 4, 5)
        who, what = ("actor", (0, 0, 1)), ("theme", (1, 6, 7))
        gold = [dict(predicate=p, roles=dict([who, what])), dict(predicate=(1, 7, 8), roles={})]
        batches = [[Frame(p, items, {}) for items in ((), (who,), (who, what), (("actor", what[1]),))],
                   [Frame(q, (who,), {})], [Frame((0, 0, 1), (), {})], [Frame((1, 7, 8), (), {})]]
        samples, counts = supervise(batches, gold)
        self.assertEqual([x[1] for x in samples], ["reject", "reject", "linked", "reject",
                                                  "reject", "reject", "empty"])
        self.assertEqual(counts["wrong_predicate_same_role_span"], 1)
        self.assertEqual(counts["no_event_turn"], 1)
        self.assertEqual(counts["wrong_span"], 1)

    def test_legal_three_way_competition_and_fixed_slots(self):
        model = Predicate(2, {})
        for text in ("我买了茶。", "我昨天买了茶。"):
            u = memory.Utterance(0, dict(speaker="a", text=text))
            path = [next(c for c in lattice.propose(text) if c.word == "买")]
            for winner in ("reject", "empty", "linked"):
                head = Competition({name: (1 if winner == name else -1, {}) for name in ("empty", "linked")})
                initial = memory.State()
                score, state, events, pools = branch(initial, u, path, model, head)
                self.assertIsNone(initial.last)
                self.assertTrue(pools)
                if winner == "reject" or (winner == "empty" and "昨天" in text):
                    self.assertFalse(events)
                    self.assertEqual(score, -2)
                    self.assertIsNone(state.last)
                else:
                    self.assertEqual(len(events), 1)
                    self.assertEqual(bool(events[0]["roles"]), winner == "linked")
                    self.assertFalse(events[0]["memory_eligible"])
                    if "昨天" in text:
                        self.assertEqual(events[0]["roles"]["time"], (0, 1, 3))

    def test_no_role_bypasses_source_filter_or_compatibility(self):
        u = memory.Utterance(0, dict(speaker="a", text="我买了茶。"))
        path = [next(c for c in lattice.propose(u.text) if c.word == "买")]
        head = Competition({"empty": (-1, {}), "linked": (1, {})})
        with patch.object(memory, "argument_options", return_value=[memory.EMPTY]):
            self.assertFalse(branch(memory.State(), u, path, Predicate(1, {}), head)[2])
        with patch.object(engine, "compatible", return_value=False):
            self.assertFalse(branch(memory.State(), u, path, Predicate(1, {}), head)[2])

    def test_three_class_margins(self):
        samples = [({"x": 1}, "empty"), ({"x": 2, "y": 1}, "linked"), ({"y": -2}, "reject")]
        head = SparseHead.fit(samples)
        compiled = Competition.compile(head)
        for x, _ in samples:
            logits = head.model.decision_function(head.vectorizer.transform([x]))[0]
            for i, name in enumerate(("empty", "linked")):
                self.assertAlmostEqual(compiled.score(name, x), logits[i] - logits[2])
        with self.assertRaisesRegex(ValueError, "missing frame"):
            Competition.compile(SparseHead.fit(samples[1:]))

    def test_training_empty_can_only_come_from_real_proposals(self):
        rows = inputs()[0]
        rows = [rows[i] for i in (0, 40, 51, 100)]
        model, stats = fit(rows, cut)
        pools = {r["id"]: freeze(r["turns"], Triggers(stats["width"], None, None, cut))[0] for r in rows}
        miss = Predicate(-2, {})
        samples, counts = training_rows(rows[1], pools[rows[1]["id"]], miss)
        self.assertEqual(counts["empty"], 1)
        self.assertEqual(counts["empty_on_path"], 0)
        self.assertEqual(len(samples), counts["null_options"])
        saved = engine.decode_path, engine.paths, engine.propose
        with patch.object(engine, "forced_path", side_effect=AssertionError):
            head, info = fit_frames(rows, pools, dict.fromkeys((r["family"] for r in rows), model))
            for row in rows:
                turns, pool = row["turns"], pools[row["id"]]
                batches, original, chart = collect(turns, pool, model)
                self.assertEqual((original, chart), replay(turns, pool, model))
                result, used = joint_replay(turns, pool, model, head)
                self.assertEqual(used, chart)
                self.assertEqual(result["candidates"], original["candidates"])
                self.assertTrue({tuple(x["predicate"]) for x in result["events"]} <= chart)
                self.assertFalse(joint_replay(turns, pool, miss, head)[0]["events"])
            with self.assertRaises(AttributeError):
                joint_replay(turns, pool, model, SimpleNamespace())
        self.assertEqual(saved, (engine.decode_path, engine.paths, engine.propose))

    def test_paired_study_keeps_missing_eligibility_unknown(self):
        from scripts.study_m2_101 import benchmark, evaluate
        train = inputs()[0]
        rows = [train[i] for i in (0, 40, 51, 100)]
        model, stats = fit(rows, cut)
        proposer = Triggers(stats["width"], None, None, cut)
        pools, parents = {}, []
        for r in rows:
            pool, parent = freeze(r["turns"], proposer)
            pools[r["id"]] = pool
            parents.append(parent)
        head, info = fit_frames(rows, pools, dict.fromkeys((r["family"] for r in rows), model))
        results, paths, costs = benchmark(rows, proposer, model, head, pools, parents)
        entries = evaluate(rows, pools, results, paths)
        self.assertEqual(entries["default"]["metrics"], entries["B"]["metrics"])
        self.assertEqual(entries["pos"]["primary_delta"], dict(default=0, pos=0))
        self.assertEqual(costs["joint"]["calls"], 4)
        for name in ("joint", "predicate"):
            changes = entries[name]["vs_pos"]["counts"]
            self.assertEqual(changes["added_history"], changes["added_history_eligibility_unknown"])
        results["joint"][0]["candidates"].clear()
        with self.assertRaises(ValueError):
            evaluate(rows, pools, results, paths)
