"""Independent geometry checks and cross-run consistency for the BIO study."""
import json
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import study_bio29 as study


class VetoTest(unittest.TestCase):
    def test_separate_anchors_and_arguments(self):
        turns = [dict(text='🌧捡雨伞，收衣服。'), dict(text='捡雨伞。')]
        p, q, local, head, later, stranger = ((0, 2, 3), (0, 6, 7), (0, 3, 5),
                                               (0, 4, 5), (0, 7, 9), (1, 1, 3))
        active = {p, local, head, later, stranger}
        prediction = [('P', p, .8), ('P', q, .8), ('theme', local, .9),
                      ('theme', later, .8), ('theme', stranger, .8)]
        for policy, expected in [('typed', {local, head, later}), ('exact', {local, later}),
                                 ('contained', {head}), ('clause', {local, head})]:
            with self.subTest(policy=policy):
                self.assertEqual(set(study.cuts(turns, active, prediction, policy)), expected)
        self.assertEqual(set(study.cuts(turns, active | {q}, prediction, 'clause')), {local, head, later})
        self.assertFalse(study.cuts(turns, active - {p}, prediction, 'typed'))

    def test_reverse_clause_generator_and_crossing(self):
        turns = [dict(text='🍵茶，喝')]
        anchor, tea = (0, 4, 5), (0, 2, 3)
        active = [anchor, tea, (0, 2, 4)]
        decoded = [('theme', [0, 0, 3], .9), ('P', anchor, .7)]
        self.assertEqual(study.cuts(turns, active, iter(decoded), 'typed'),
                         {tea: ('theme', (0, 0, 3))})
        self.assertFalse(study.cuts(turns, active, decoded, 'clause'))
        self.assertFalse(study.cuts(turns, active, [], 'typed'))
        self.assertFalse(study.cuts(turns, active,
                         [('P', (0, 0, 2), .8), ('theme', (0, 2, 4), .6)],
                         'clause'))

    def test_invalid_inputs_fail_before_veto(self):
        turns = [dict(text='🍵茶喝')]
        for bad in [(0, 1, 2), (0, 2, 2), (0, 2, 5), (1, 0, 1), (False, 0, 2)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                study.cuts(turns, [], [('P', bad, .9)], 'typed')
            with self.assertRaises(ValueError):
                study.cuts(turns, [bad], [], 'typed')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            study.cuts(turns, [], [('P', (0, 0, 3), .9), ('actor', (0, 2, 3), .8)], 'typed')
        with self.assertRaisesRegex(ValueError, 'role'):
            study.cuts(turns, [], [('bogus', (0, 0, 2), .8)], 'typed')
        with self.assertRaisesRegex(ValueError, 'policy'):
            study.cuts(turns, [], [], 'typo')

    def test_consensus_intersects_predicates_and_preserves_pool(self):
        turns = [dict(text='捡雨伞帽')]
        spans = [(0, i, i+1) for i in range(4)]
        original = [dict(span=list(p), score=.85, evidence=['primary']) for p in spans]
        original[-1]['evidence'] = [study.r.ALT]
        snapshot = json.dumps(original)
        decodes = [[('P', spans[0], .9), ('theme', (0, 1, 4), .7)],
                   [('P', spans[0], .8), ('location', spans[2], .8)]]
        trace = []
        with (patch.object(study.r.api, 'predict_candidates', return_value=original),
              patch.object(study.r.competition, 'compete', return_value=original),
              patch.object(study.r.segments, 'rerank', return_value=original),
              patch.object(study.r, 'decode', side_effect=decodes)):
            result = study.select(turns, models=dict(typed=1, independent=2),
                                  competition={}, segment={}, arm='consensus', trace=trace)
        self.assertEqual(json.dumps(original), snapshot)
        self.assertEqual(trace, [{spans[2]: ('theme', (0, 1, 4))}])
        self.assertEqual([tuple(x['span']) for x in result], spans)
        self.assertEqual(study.r.active(result), set(spans[:2]))
        self.assertEqual(result[2]['score'], .45)

    def test_reject_duplicate_ids_family_normalized_and_masked_overlap(self):
        def row(i, family, text):
            return dict(id=i, family=family, turns=[dict(text=text)],
                        gold=dict(events=[dict(predicate=[0, 0, 1], roles={})]))
        first = row(1, 'a', '写信')
        for other in [row(1, 'b', '吃饭'), row(2, 'a', '吃饭'),
                      row(2, 'b', '写信。'), row(2, 'b', '寄信')]:
            with self.assertRaisesRegex(ValueError, 'overlap'):
                study.check_partition([first], [other])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            study.check_partition([first, first], [row(2, 'b', '吃饭')])
        with self.assertRaisesRegex(ValueError, 'installed heads'):
            study.evaluate([([first], [row(2, 'b', '吃饭')])], dev=True)

    def test_recorded_results_match_independently_routed_veto(self):
        directory = Path(__file__).resolve().parents[1] / 'reports/s90-final/v3'
        original, extra = [json.loads((directory / name).read_bytes())
                           for name in ('BIO29.json', 'BIO29-cuts.json')]
        self.assertEqual(sha256(Path(study.__file__).read_bytes()).hexdigest(), extra['script'])
        self.assertEqual(original['inputs'], extra['inputs'])
        train, dev = study.r.datasets()
        self.assertEqual(extra['isolation'], study.audit(train, dev))
        self.assertEqual([f['held_families'] for f in original['folds']],
                         [sorted({row['family'] for row in held})
                          for _, held in study.r.checked_splits(train)])
        for name, digest in study.r.inputs().items():
            if '/data/' in name or name.endswith('.json'):
                self.assertEqual(digest, original['inputs'][name], name)
        for split in ('oof', 'dev'):
            self.assertEqual(set(extra[split]), set(study.STUDIES))
            for arm, old in [('reference', 'reference'), ('typed', 'typed_veto')]:
                with self.subTest(split=split, arm=arm):
                    def metrics(row):
                        return {k: v for k, v in row.items() if not k.startswith('cpu_') and k != 'veto'}
                    self.assertEqual(metrics(extra[split][arm]), metrics(original[split][old]))
            for row in extra[split].values():
                self.assertAlmostEqual(row['role_f1'], 2 * row['role_hit'] /
                                       (row['role_gold'] + row['role_predicted']), delta=5e-7)
                self.assertEqual(row['predicate_changes']['lost_tp'],
                                 row['veto']['counts']['indirect_loss'] +
                                 sum(item['count'] for item in row['veto']['lost_predicates']))


if __name__ == '__main__':
    unittest.main()
