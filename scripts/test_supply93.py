"""Geometry, training isolation and real decoder contract checks for the supply study."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import Mock, patch

from s90_lanes.argument import transfer57
from scripts import study_supply93 as study
from scripts.supply93 import Sources, bio_labels, fit_sequence, ngrams, pairs, sequence_mentions, walk


def turns(*texts):
    return [dict(text=text, speaker="user") for text in texts]


def edges(dialogue, predicate, spans, *, revisions=(), segments=None, local=False):
    context = dict(events=[], segments=segments or [0] * len(dialogue), revisions=list(revisions))
    candidates = [dict(span=list(predicate), score=.8, evidence=[])]
    blocked = {}
    proposed = list(pairs(dialogue, candidates, context, spans, local=local, blocked=blocked))
    return {key for key, _ in proposed}, blocked


class SourceModels(TestCase):
    def test_nonoverlapping_chain_and_all_substrings(self):
        self.assertIsNone(bio_labels("🚲画册", {(0, 3), (1, 3)}))
        self.assertEqual(bio_labels("🚲画册", {(0, 1), (1, 3)}), ["B", "B", "I"])
        self.assertEqual(list(ngrams("🚲画册", 2)), [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)])
        with self.assertRaises(ValueError):
            bio_labels("🚲", {(0, 2)})

    def test_chain_masks_illegal_inside_and_flushes_final(self):
        weights = {("bias", "I"): 10, ("char=画", "B"): 2}
        self.assertEqual(list(sequence_mentions("🚲画册", weights)), [(1, 3)])
        self.assertEqual([tag for _, tag, _ in walk("🚲画册", weights)], ["O", "B", "I"])
        data = [("🚲画册", ["O", "B", "I"]), ("相片", ["B", "I"])]
        self.assertEqual(fit_sequence(data), fit_sequence(data))

    def test_independent_arms_preserve_utf16_and_overlap(self):
        head = Mock()
        head.winners.side_effect = lambda features: [("span", .9)] * len(features)
        model = Sources({("bias", "I"): 10, ("char=画", "B"): 2}, 2, head, {})
        dialogue = turns("🚲画册")
        self.assertEqual(model.propose(dialogue, "D"), [(0, 2, 4)])
        head.winners.assert_not_called()
        with patch("scripts.supply93.walk", side_effect=AssertionError):
            spans = model.propose(dialogue, "E")
        self.assertEqual(spans, [(0, 0, 2), (0, 0, 3), (0, 2, 3), (0, 2, 4), (0, 3, 4)])
        self.assertEqual(spans, model.propose(dialogue, "union"))

    def test_no_future_overlap_or_outside_window(self):
        dialogue = turns("画册", "包", "茶", "桥", "邮局", "🚲送花", "画")
        pred = (5, 2, 3)
        offered, blocked = edges(dialogue, pred, [(0, 0, 2), (1, 0, 1), (5, 0, 2), (5, 0, 3), (6, 0, 1)])
        self.assertEqual(offered, {(pred, (1, 0, 1)), (pred, (5, 0, 2))})
        self.assertEqual(blocked[pred, (5, 0, 3)], "overlap")

    def test_history_boundary_reasons_are_distinct(self):
        history = (0, 0, 1)
        pred = (1, 0, 1)
        dialogue = turns("我说。", "送花。")
        other = [dialogue[0], dict(dialogue[1], speaker="other")]
        cases = [(dialogue, {"segments": [0, 1]}, "segment"), (dialogue, {"local": True}, "local_ablation"),
                 (other, {}, "speaker"), (turns("他说。", "送花。"), {}, "pronoun"),
                 (turns("我听说。", "送花。"), {}, "unavailable_origin"),
                 (dialogue, {"revisions": [dict(predicate=list(pred))]}, "revision")]
        for messages, options, reason in cases:
            offered, blocked = edges(messages, pred, [history], **options)
            self.assertFalse(offered)
            self.assertEqual(blocked[pred, history], reason)

    def test_stages_reconcile_gains_and_losses(self):
        pred, first, second = (1, 0, 1), (0, 0, 1), (0, 1, 2)
        row = dict(gold=dict(events=[dict(predicate=pred, roles=dict(actor=first, theme=second))]))
        original = dict(predicate=pred, role="actor", span=first, evidence=["frame:subject"])
        fresh = dict(predicate=pred, role="theme", span=second, evidence=["supply93:D"])
        base = dict(candidates=[dict(predicate=pred)], argument_candidates=[original])
        output = dict(base, argument_candidates=[fresh], triples=[fresh])
        trace = dict(active=True, added=[(pred, "theme", second)], mentions=[second], edges=[(pred, second)])
        result = study.coverage([row], [base], [output], [trace])
        self.assertEqual(result["lost"], {"history:actor:frame:subject": 1})
        self.assertEqual(result["stage"], {"selected": 1})
        self.assertEqual(result["totals"]["additions_exact"], result["totals"]["dropped_exact"])

    def test_held_train_families_and_unchanged_decoder_after_inference(self):
        train = study.inputs()[0]
        sample = train[:20:5]
        original = deepcopy(sample)
        real_refine = transfer57.refine
        with patch.object(Sources, "fit", wraps=Sources.fit) as calls:
            models, info = study.fit(sample)
        self.assertEqual(calls.call_count, 5)
        for fold, call in zip(info["folds"], calls.call_args_list[:4], strict=True):
            self.assertTrue(set(fold["held"]).isdisjoint(row["family"] for row in call.args[0]))
        report = study.evaluate(train[20:35:5], models)
        self.assertEqual(set(report), set(study.ARMS))
        self.assertEqual(original, sample)
        self.assertIs(transfer57.refine, real_refine)
        with patch.object(study, "decode_dialogue", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            study.infer(turns("茶。"), "D", models)
        self.assertIs(transfer57.refine, real_refine)
