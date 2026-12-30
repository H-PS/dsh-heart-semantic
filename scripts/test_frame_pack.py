import itertools
import random
import unittest

from scripts.frame_pack import Frame, solve


def node(x, score, *links, t=0):
    return Frame((t, x, x+1), score, tuple(links))


class Pack(unittest.TestCase):
    def test_exact_beats_heaviest_first_and_can_keep_shared_argument(self):
        a = node(0, .8, ((0, 6, 8), .55))
        b = node(2, .99, ((0, 0, 1), .55), ((0, 4, 5), .55))
        c = node(4, .8, ((0, 6, 8), .55))
        for items in itertools.permutations([a, b, c]):
            selection = solve(items, "local_mass")
            self.assertEqual(selection.lost, (b.span,))
            self.assertEqual(selection.edges, ((a.span, b.span), (b.span, c.span)))

    def test_history_cannot_outvote_local_support(self):
        a = node(0, .8, ((0, 3, 4), .99), t=1)
        b = node(2, .7, ((1, 0, 1), .7), t=1)
        old = node(3, .6)
        self.assertEqual(solve([a, b, old], "local_mass").lost, (a.span,))
        self.assertEqual(solve([a, b, old], "prior").lost, (b.span,))

    def test_half_open_partial_crossing_but_not_adjacency(self):
        a = Frame((0, 1, 4), .9, ())
        b = node(7, .6, ((0, 3, 5), .6))
        c = node(5, .6, ((0, 4, 5), .6))
        self.assertEqual(solve([b, c, a], "local_mass").lost, (b.span,))

    def test_equal_scores_prefer_cardinality_then_earliest(self):
        a = node(0, .7)
        b = node(2, .9, ((0, 0, 1), .75), ((0, 4, 5), .75))
        c = node(4, .7)
        self.assertEqual(solve([a, b, c], "prior").lost, (b.span,))
        d = node(5, .7, ((0, 0, 1), .7))
        self.assertEqual(solve([d, a], "prior").lost, (d.span,))
        self.assertEqual(solve([node(0, .5)], "local_mass").lost, ())

    def test_bound_applies_to_each_turn(self):
        items = [node(i, .7, t=t) for t in range(50) for i in range(8)]
        self.assertEqual(solve(items, "prior").lost, ())
        with self.assertRaises(ValueError):
            solve(items + [node(8, .8)], "prior")

    def test_invalid_inputs_never_silently_elide_a_predicate(self):
        a = node(0, .6)
        for items in ([a, a], [node(0, float("nan"))], [node(0, .9, ((1, 0, 1), .6))]):
            with self.assertRaises(ValueError):
                solve(items, "prior")
        with self.assertRaises(ValueError):
            solve([a], "tuned")

    def test_exhaustive_oracle_for_random_turns(self):
        rng = random.Random(48)
        for _ in range(80):
            n = rng.randint(1, 8)
            weights = [rng.randrange(51, 100) for _ in range(n)]
            pairs = {(i, j) for i, j in itertools.combinations(range(n), 2) if rng.random() < .42}
            nodes = [node(i, w/100, *[((0, j, j+1), .6) for k, j in sorted(pairs) if k == i])
                     for i, w in enumerate(weights)]
            sets = (x for size in range(n+1) for x in itertools.combinations(range(n), size)
                    if not pairs.intersection(itertools.combinations(x, 2)))
            keep = min(sets, key=lambda x: (-sum(weights[i]-50 for i in x), -len(x), x))
            self.assertEqual(solve(nodes, "prior").lost,
                             tuple(item.span for i, item in enumerate(nodes) if i not in keep))


class Intervention(unittest.TestCase):
    def test_joint_gate_preserves_every_uncontested_frame_and_both_pools(self):
        from scripts.frame_pack import intervene
        from s90_lanes.eval.worker import measure
        from s90_lanes.eval.dataset import read_rows
        from s90_lanes.joint import api
        from s90_lanes.argument import transfer57

        rows = read_rows("train")
        samples = [rows[i]["turns"] for i in (0, 1, 16, 45)]

        def decode():
            return measure(samples, route="s90-engine-modal")["outputs"]

        base = decode()
        before = (api._normalise_arguments, api._frame_confidence, transfer57.requires_support)
        for arm in ("prior", "local_mass"):
            with intervene(arm) as records:
                actual = decode()
            self.assertEqual(sum(len(out["triples"]) for out in actual),
                             23 if arm == "local_mass" else 22)
            self.assertEqual(records[2].lost, ((0, 7, 8),) if arm == "local_mass" else ((0, 5, 6),))
            self.assertEqual(before, (api._normalise_arguments, api._frame_confidence, transfer57.requires_support))
            self.assertEqual([len(r.edges) for r in records], [0, 1, 1, 3])
            self.assertEqual([len(r.lost) for r in records], [0, 1, 1, 2])
            for old, new, selection in zip(base, actual, records, strict=True):
                self.assertEqual(old["candidates"], new["candidates"])
                self.assertEqual(old["argument_candidates"], new["argument_candidates"])
                for field in ("events", "triples"):
                    self.assertEqual([e for e in old[field] if tuple(e["predicate"]) not in selection.lost],
                                     new[field])
        self.assertEqual(base, decode())

    def test_exception_restores_engine(self):
        from scripts.frame_pack import intervene
        from s90_lanes.joint import api
        saved = api._normalise_arguments, api._frame_confidence
        with self.assertRaisesRegex(RuntimeError, "cancel"):
            with intervene("local_mass"):
                self.assertNotEqual(saved, (api._normalise_arguments, api._frame_confidence))
                raise RuntimeError("cancel")
        self.assertEqual(saved, (api._normalise_arguments, api._frame_confidence))

    def test_filtered_link_or_inactive_frame_cannot_knock_out_another_frame(self):
        from scripts.frame_pack import intervene
        from s90_lanes.joint import api

        def conflicts(text, a, b, confidence=.9, linked=.8):
            turns = [{"speaker": "u", "text": text}]
            preds = [{"predicate": [0, a, a+1], "confidence": confidence},
                     {"predicate": [0, b, b+1], "confidence": .9}]
            links = [dict(predicate=[0, b, b+1], role="theme", span=[0, a, a+1], confidence=linked)]
            with intervene("local_mass") as seen:
                api._normalise_arguments(turns, links, preds, infer=False)
            return len(seen[0].edges)

        self.assertEqual(conflicts("我想去看", 1, 3), 1)
        self.assertEqual(conflicts("我想去看", 1, 3, confidence=.6), 0)
        self.assertEqual(conflicts("我想去看", 1, 3, linked=.5), 0)
        self.assertEqual(conflicts("说错了，我去看", 0, 6), 0)
        self.assertEqual(conflicts("还没去看", 0, 3), 0)

    def test_unknown_objective_refused_before_reading_dialogues(self):
        from scripts.frame_pack import intervene
        with self.assertRaisesRegex(ValueError, "objective"):
            with intervene("local"):
                pass
