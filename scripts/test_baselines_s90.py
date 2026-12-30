"""Contract checks for the isolated legacy comparison. Never refit or run a full split."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from baselines.s89_b.legacy import Legacy
from scripts import baseline_predictors as bp
from scripts.compare_baselines_s90 import inputs, run, verify, DEFAULT
from scripts.fit_baselines_s90 import prepare
from s90_lanes.eval.dataset import read_rows
from s90_integrated.schema import validate_span


class Baselines(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read_rows("train")[:3]

    def test_preparation_does_not_mix_gold_into_base(self):
        data = prepare(self.rows)
        stripped = [dict(row, gold=dict(events=[])) for row in self.rows]
        blind = prepare(stripped)
        self.assertEqual(data["base"], blind["base"])
        self.assertEqual(data["input"], blind["input"])
        self.assertNotEqual(data["gold"], blind["gold"])
        for item in data["input"]:
            self.assertEqual(set(item), {"turns"})
        for row in data["gold"]:
            self.assertLessEqual({t["role"] for t in row["triples"]}, {"actor", "theme"})

    def test_legacy_emissions_match_and_early_proposals_are_preserved(self):
        for route, predict in (("S87", bp.s87), ("S88", bp.s88)):
            engine = Legacy(route)
            for row in self.rows:
                turns = row["turns"]
                old, _ = engine.run(turns)
                observed = predict(turns)
                self.assertEqual(old["events"], [dict(e, predicate=tuple(e["predicate"]), implicit=False)
                                                 for e in observed["events"]])
                props = {tuple(t["predicate"]) for t in observed["candidates"]}
                self.assertTrue(any(p[0] < len(turns)-1 for p in props))
                self.assertLessEqual({tuple(t["predicate"]) for t in old["candidates"]}, props)

    def test_pool_is_scored_causal_and_namespaced(self):
        turns = [dict(speaker="A", text="🧺我买了菜。"), dict(speaker="B", text="谁买的？")]
        original = deepcopy(turns)
        for predict in (bp.s87, bp.s88, bp.s87_fit, bp.s88_fit, bp.local_s89):
            result = predict(turns)
            props = {tuple(validate_span(t["predicate"], turns)) for t in result["candidates"]}
            self.assertTrue(props)
            for item in result["argument_candidates"]:
                self.assertIn(tuple(item["predicate"]), props)
                self.assertLessEqual(validate_span(item["span"], turns)[0], item["predicate"][0])
            self.assertEqual(turns, original)

    def test_injected_proposal_model_ignores_default_cache(self):
        from pred89 import propose
        with patch.object(propose, "_MODEL", {"bad": True}):
            self.assertTrue(bp.local_s89(self.rows[0]["turns"])["candidates"])
            self.assertEqual(propose._MODEL, {"bad": True})

    def test_failure_restores_original_functions(self):
        backend, _, _ = bp._load("s87")
        original = backend.featurize_link
        recovery = backend.propose_recovery_predicates
        with patch.object(bp._Trace, "observe_link", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                bp.s87(self.rows[0]["turns"])
        self.assertIs(backend.featurize_link, original)
        self.assertIs(backend.propose_recovery_predicates, recovery)

    def test_replay_and_no_overwrite(self):
        with patch("builtins.print"):
            verify(DEFAULT)
        with TemporaryDirectory() as directory, self.assertRaises(FileExistsError):
            run(Path(directory))
        with patch("scripts.compare_baselines_s90.DEV", "unknown"):
            with self.assertRaisesRegex(ValueError, "changed split"):
                inputs()
