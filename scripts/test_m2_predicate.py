from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from baselines.s89_b import engine, lattice
from scripts import m2_predicate as p
from scripts.m2_frozen import measure, replay
from scripts.test_m2_frozen import cut


class PredicateTests(TestCase):
    def test_margin_matches_sklearn_even_with_unknown_ngrams(self):
        text = "🌧甲乙丙丁戊己庚辛。"
        cues = lattice.propose(text, explore=True)
        rows = [p.features(text, c) for c in cues]
        head = p.SparseHead.fit([(r, i % 2) for i, r in enumerate(rows)])
        compiled = p.Predicate.compile(head)
        for sentence in (text, text.replace("甲", "山")):
            for c in lattice.propose(sentence, explore=True):
                x = head.vectorizer.transform([p.features(sentence, c)])
                self.assertAlmostEqual(compiled.predicate(sentence, c), head.model.decision_function(x)[0])

    def test_floor_pruning_and_replay(self):
        text = "🌧甲乙丙丁戊己庚辛。"
        turns = [dict(speaker="a", text=text)]
        pool, _ = p.freeze(turns, p.Triggers(1, None, None, cut))
        self.assertTrue(pool.extras)
        for score in (-1.01, -1, 2):
            model = p.Predicate(score, {})
            below, path = p.chart(turns, pool, model)
            self.assertEqual(path, replay(turns, pool, model)[1])
            self.assertEqual(bool(below), score < -1)
            self.assertEqual(bool(path), score >= -1)
            self.assertFalse(below & path)
        changed = replace(pool, extras=pool.extras | {(6, 1, 2)})
        with self.assertRaises(ValueError):
            p.chart(turns, changed, model)

    def test_locked_manifest_and_family_crossfit(self):
        rows = p.inputs()[0][::50]
        with patch.object(engine, "forced_path", side_effect=AssertionError):
            grouped, full, fits = p.crossfit(rows, cut)
            for (held, training), info in zip(p.families(rows), fits[:-1], strict=True):
                self.assertEqual(info["held"], sorted(held))
                self.assertEqual(info["train"], p.digest(training))
                self.assertEqual(len(held), 1)
                self.assertIsNot(full, grouped[next(iter(held))])
            choose = lambda _: p.Triggers(2, None, None, cut)
            _, expected = measure(rows, choose)
            pools, _ = p.locked(rows, choose, expected)
            for key in ("predictions", "frozen"):
                with self.assertRaisesRegex(ValueError, "drift"):
                    p.locked(rows, choose, dict(expected, **{key: {}}))
            counts = p.audit(rows, pools, lambda r: grouped[r["family"]])["counts"]
            for suffix in ("", "_hit"):
                self.assertEqual(counts["extra" + suffix],
                                 sum(counts[n + suffix] for n in ("below", "chart", "pruned")))
