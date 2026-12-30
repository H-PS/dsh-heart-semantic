import unittest
from copy import deepcopy
from unittest.mock import patch

from scripts import study_link84 as study


def argument(predicate, span, role="actor", confidence=.8):
    return dict(predicate=predicate, span=span, role=role, confidence=confidence)


class GuardTest(unittest.TestCase):
    def test_exact_local_support_only(self):
        origin, target = [0, 5, 6], [1, 0, 1]
        candidates = [dict(span=origin, evidence=[])]
        pool = [argument(origin, [0, 0, 2]), argument(origin, [0, 2, 3], confidence=.7),
                argument(target, [0, 0, 2]), argument(target, [0, 2, 3]),
                argument(target, [0, 0, 2], "theme"), argument(target, [0, 0, 3]),
                argument(target, [0, 2, 3], confidence=.5), argument(target, [0, 2, 3], confidence=.4)]
        snapshot = deepcopy(pool)
        context = dict(revisions=[])
        guarded = study.restrict(pool, candidates, context, "same_role")
        self.assertEqual([item["confidence"] for item in guarded], [.8, .7, .8, .5, .5, .5, .5, .4])
        self.assertEqual(pool, snapshot)
        for arm in ("base", "clock", "clock_revised_role"):
            self.assertEqual(study.restrict(pool, candidates, context, arm), pool)
        candidates[0]["evidence"] = ["fusion:alternative"]
        self.assertEqual(study.restrict(pool, candidates, context, "same_role")[2]["confidence"], .5)

    def test_revision_scope_is_source_turn_not_predicate(self):
        pool = [argument([2, 2, 3], [turn, 0, 1]) for turn in (0, 1, 2)]
        context = dict(revisions=[dict(predicate=[1, 4, 5])])
        output = study.restrict(pool, [], context, "clock_revised_role")
        self.assertEqual([item["confidence"] for item in output], [.8, .5, .8])
        with self.assertRaises(ValueError):
            study.restrict(pool, [], context, "clock_typo")

    def test_clock_cutoff_and_cross_speaker(self):
        turns = [dict(speaker="user", text=text) for text in ("🛶租船", "几点？", "改成走路")]
        revision = dict(predicate=[0, 2, 3], span=[2, 0, 1], turn=2, type="correction", prior_status="asserted")
        context = dict(revisions=[revision], events=[])
        self.assertEqual(study.link._deadlines(turns, context, False)[1], {0: 0})
        self.assertEqual(study.link._deadlines(turns, context, True)[1], {0: 2})
        turns[2]["speaker"] = "assistant"
        self.assertEqual(study.link._deadlines(turns, context, True)[1], {0: 0})

    def test_missing_hook_and_exception_restore(self):
        deadlines = study.link._deadlines
        for route, module in zip(study.ROUTES, (study.link, study.transfer57), strict=True):
            original = module.refine
            with patch.object(study, "decode_dialogue", return_value={}), self.assertRaises(RuntimeError):
                study.infer([], route, "clock")
            with patch.object(study, "decode_dialogue", side_effect=ValueError), self.assertRaises(ValueError):
                study.infer([], route, "base")
            self.assertIs(module.refine, original)
            self.assertIs(study.link._deadlines, deadlines)

    def test_clock_flag_must_reach_deadlines(self):
        def missing_clock(turns, route):
            study.link.refine([], [], [], {})
            return dict(diagnostics=dict(errors=[]))

        with patch.object(study.link, "refine", return_value=[]), patch.object(study, "decode_dialogue", missing_clock):
            with self.assertRaisesRegex(RuntimeError, "clock"):
                study.infer([], study.ROUTES[0], "clock")


class AuditTest(unittest.TestCase):
    def test_rescoring_only(self):
        item = dict(predicate=[0, 2, 3], evidence=[], confidence=.6)
        self.assertEqual(study.proposal_changes([item], [dict(item, confidence=.7)]), 1)
        for changed in ([], [dict(item, predicate=[0, 1, 3])], [dict(item, evidence=["other"])], [item, item]):
            with self.assertRaises(ValueError):
                study.proposal_changes([item], changed)
        with self.assertRaisesRegex(ValueError, "pre-refine"):
            study.activity([dict(input=[item])], [dict(input=[dict(item, confidence=.7)])], [{}])

    def test_wrong_reference_swap_and_claim_regression(self):
        predicate = [2, 0, 1]
        gold = dict(predicate=predicate, roles=dict(actor=[0, 0, 1]), factuality="possible", memory_eligible=False)
        row = dict(family="散步", gold=dict(events=[gold]))
        before = dict(candidates=[], events=[gold], triples=[argument(predicate, [0, 0, 1])])
        after = dict(candidates=[], events=[dict(gold, factuality="asserted", memory_eligible=True)],
                     triples=[argument(predicate, [1, 0, 1])])
        change = study.delta([row], [before], [after])
        self.assertEqual(change["history_additions"], {"actor:wrong_turn": 1})
        for key in ("lost_history_true", "added_history_false", "fact_broken", "added_factuality_false",
                    "added_memory_eligible_false", "added_history_asserted", "added_history_eligible"):
            self.assertEqual(change["counts"][key], 1)
        with self.assertRaises(ValueError):
            study.delta([row], [before], [])

    def test_prior_mismatch_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "role_gold"):
            study.compare(dict(role_gold=440), dict(role_gold=441), "test")

    def test_incomplete_family_audit(self):
        with self.assertRaisesRegex(ValueError, "unaligned"):
            study.family_audit([], [{}], [])
        with self.assertRaisesRegex(ValueError, "two families"):
            study.family_audit([dict(family="x")] * 2, [{}, {}], [{}, {}])

    def test_dev_replay(self):
        report = study.run()
        self.assertEqual((report["split"], report["samples"], report["calls"], report["warmups"]), ("dev", 80, 800, 2))
        self.assertEqual(report["prior_routes"], ["s90-engine"])
        self.assertGreater(report["arms"]["s90-engine"]["base"]["prior_match"], 0)
        self.assertEqual(len(report["saved_only"]), 8)
        for route, variants in report["arms"].items():
            base = variants["base"]["independent"]
            for arm, entry in variants.items():
                with self.subTest(route=route, arm=arm):
                    review = entry["family_review"]
                    self.assertEqual(len(review["omit_delta"]), 16)
                    if arm == "base":
                        self.assertEqual((review["positive_folds"], review["history_nonworse"]), (0, 16))
                    active = entry["activity"]
                    self.assertEqual(active["refinements"], 80)
                    self.assertEqual(active["as_of_calls"], active["deadline_calls"] if arm.startswith("clock") else 0)
                    self.assertEqual(active["clock_pool_rows"], 5 if arm.startswith("clock") else 0)
                    self.assertEqual(bool(active["capped_rows"]), arm not in ("base", "clock"))
                    if arm in ("base", "clock"):
                        self.assertEqual(entry["ablation_match"], 10)
                    counts, paired = entry["independent"], entry["paired"]["counts"]
                    self.assertEqual((counts["predicate_gold"], counts["role_gold"], counts["historical_role_gold"]),
                                     (215, 440, 115))
                    self.assertEqual(paired["factuality_changed_rows"], 0)
                    self.assertEqual(counts["historical_role_hit"] - base["historical_role_hit"],
                                     paired["added_history_true"] - paired["lost_history_true"])
                    self.assertEqual(counts["historical_false"] - base["historical_false"],
                                     paired["added_history_false"] - paired["lost_history_false"])
            revised = variants["clock_revised_role"]
            self.assertEqual(revised["paired"]["counts"]["added_history_false"], 4)
            self.assertEqual(revised["paired"]["counts"]["added_history_true"], 3)
            self.assertEqual(revised["vs_clock"]["counts"]["lost_history_true"], 0)


if __name__ == "__main__":
    unittest.main()
