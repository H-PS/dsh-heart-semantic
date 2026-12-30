"""Contract tests. Artificial strings here exercise geometry and graph algorithms only."""
from copy import deepcopy
from importlib.util import find_spec
from itertools import product
from random import Random
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from baselines.s89_b import engine, lattice
from s90_integrated.schema import utf16_offsets
from scripts.study_sources82 import inputs
from scripts.study_tag97 import ARMS, evaluate, fit, infer
from scripts.tag97 import PATHS, chain_paths, chart, examples, interval_paths, ngrams


def spans(tags):
    return tuple((i, next((j for j in range(i+1, len(tags)) if tags[j] != "I"), len(tags)))
                 for i, label in enumerate(tags) if label == "B")


class StructuredTriggers(TestCase):
    def test_bio_matches_exhaustive_legal_chains(self):
        rng = Random(97)
        for n in range(1, 7):
            obs = [[str(i)] for i in range(n)]
            state = {(str(i), k): rng.random() - .5 for k in "BIO" for i in range(n)}
            trans = {(a, b): rng.random() - .5 for a in "BIO" for b in "BIO"}
            values = []
            for tags in product("BIO", repeat=n):
                if tags[0] == "I" or "OI" in "".join(tags):
                    continue
                value = sum(state[str(i), tag] for i, tag in enumerate(tags))
                value += sum(trans[a, b] for a, b in zip(tags, tags[1:]))
                values.append((value, spans(tags)))
            best = sorted(values, reverse=True)[:PATHS]
            actual = chain_paths(obs, state, trans)
            self.assertEqual([p for _, p in actual], [p for _, p in best])
            for (score, _), (expected, _) in zip(actual, best, strict=True):
                self.assertAlmostEqual(score, expected)

    def test_segment_matches_exhaustive_nonoverlapping_subsets(self):
        rng = Random(98)
        for n in range(1, 6):
            scores = {span: rng.random() - .5 for span in ngrams("a" * n, 3)}
            values = []
            for bits in product((0, 1), repeat=len(scores)):
                chosen = tuple(span for bit, span in zip(bits, scores) if bit)
                if all(a[1] <= b[0] for a, b in zip(chosen, chosen[1:])):
                    values.append((sum(scores[p] for p in chosen), chosen))
            self.assertEqual(interval_paths(n, scores), sorted(values, reverse=True)[:PATHS])

    def test_empty_path_adjacent_triggers_and_illegal_continuation(self):
        self.assertEqual(chain_paths([["a"]], {("a", "I"): 100, ("a", "O"): 1}, {})[0], (1, ()))
        self.assertEqual(interval_paths(3, {(1, 3): -1})[0], (0., ()))
        self.assertEqual(interval_paths(2, {(0, 1): 1, (1, 2): 2})[0][1], ((0, 1), (1, 2)))
        with self.assertRaises(ValueError):
            interval_paths(2, {(0, 3): 1})

    def test_training_offsets_and_overlap(self):
        row = dict(turns=[dict(text="🌉跑过")], gold=dict(events=[dict(predicate=[0, 2, 4])]))
        self.assertEqual(list(examples([row])), [("🌉跑过", [(1, 3)], ["O", "B", "I"])])
        row["gold"]["events"].append(dict(predicate=[0, 2, 3]))
        with self.assertRaises(ValueError):
            list(examples([row]))

    def test_cue_provenance_path_union_and_bound(self):
        model = Mock()
        model.paths.return_value = [(2, ((1, 2), (2, 3))), (1, ((2, 3),)), (0, ())]
        old = lattice.Cue(1, 2, "跑", "motion", ("lex",))
        cues, paths = chart("🌉跑过", [old], model, "D")
        self.assertEqual(len(cues), 2)
        self.assertIs(cues[0], old)
        self.assertEqual(cues[1].kind, "open")
        self.assertEqual(cues[1].span(1, utf16_offsets("🌉跑过")), (1, 3, 4))
        self.assertEqual(paths[-1], (0, ()))
        model.paths.return_value = [(1, tuple((i, i+1) for i in range(41)))]
        with self.assertRaises(ValueError):
            chart("字"*41, [], model, "E")

    def test_failed_prediction_restores_worker(self):
        model = Mock()
        model.paths.side_effect = RuntimeError("aborted")
        with self.assertRaises(RuntimeError):
            infer([dict(speaker="a", text="🌉跑过")], "D", model)
        self.assertIs(engine.paths, lattice.paths)
        self.assertIs(engine.propose, lattice.propose)

    @skipUnless(find_spec("pycrfsuite") and find_spec("jieba"), "optional TAG97 training environment")
    def test_end_to_end_prefix_and_held_family_projection(self):
        from jieba.posseg import cut
        train, dev, _ = inputs()
        models, _ = fit(train[::60], cut)
        sample = dev[::29]
        original = deepcopy(sample)
        report = evaluate(sample, dict.fromkeys((r["family"] for r in sample), models))
        self.assertEqual(sample, original)
        turns = sample[0]["turns"]
        for arm in ARMS:
            self.assertEqual(report[arm]["calls"], 3)
            result = infer(turns, arm, models[arm])[0]
            prefix = infer(turns[:1], arm, models[arm])[0]
            for key in ("candidates", "events", "triples", "argument_candidates"):
                self.assertEqual([t for t in result[key] if not t["predicate"][0]], prefix[key])
