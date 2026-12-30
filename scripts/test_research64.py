"""Isolation, matched supervision, conservative decisions and exact history accounting."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts import research64 as study


def fixture():
    turns = [dict(speaker='甲', text='🌿桌子和柜子'), dict(speaker='乙', text='我搬了')]
    predicate = dict(predicate=[1, 1, 2], kind='explicit', confidence=.9, evidence=[])
    theme = dict(predicate, role='theme', span=[0, 5, 7])
    rival = dict(theme, span=[0, 2, 4], confidence=.4)
    actor = dict(predicate, role='actor', span=[1, 0, 1])
    event = dict(predicate, arguments=[theme, actor], status='asserted', factuality='asserted',
                 quoted=False, hypothetical=False, negated=False, source='speaker',
                 memory_eligible=False, unresolved=False)
    output = dict(events=[event], candidates=[predicate], triples=[theme, actor],
                  argument_candidates=[theme, actor, rival])
    gold = dict(predicate=predicate['predicate'], roles=dict(theme=rival['span'], actor=actor['span']),
                status='asserted', factuality='asserted')
    row = dict(id='case', family='move', turns=turns, gold=dict(events=[gold]))
    return row, output, study.base.key(theme), tuple(rival['span'])


class Isolation(TestCase):
    def test_real_replay_without_dev_gold_until_scoring(self):
        data = study.base.datasets()
        train, dev = data
        validate = study.check_partitions
        fit = study.learn
        score = study.opportunity
        hidden = []
        allowed = {id(row) for row in train}
        fits = []

        def hide_labels(parts):
            validate(parts)
            hidden.extend(row.pop('gold') for row in dev)

        def train_only(rows, scenes):
            self.assertTrue({id(row) for row in rows} <= allowed)
            fits.append(len(rows))
            return fit(rows, scenes)

        def restore_for_scoring(rows, outputs, scenes):
            if rows is dev:
                self.assertEqual(len(fits), study.FOLDS + 1)
                for row, gold in zip(rows, hidden, strict=True):
                    self.assertNotIn('gold', row)
                    row['gold'] = gold
            return score(rows, outputs, scenes)

        with (study.threadpool_limits(limits=1), patch.object(study.base, 'datasets', return_value=data),
              patch.object(study, 'check_partitions', hide_labels), patch.object(study, 'learn', train_only),
              patch.object(study, 'opportunity', restore_for_scoring)):
            report = study.run()
        self.assertEqual(fits, [160] * study.FOLDS + [200])
        for part in ('train_oof', 'dev'):
            arms = report[part]['arms']
            self.assertEqual(set(arms), set(study.ARMS))
            before = arms['base']['metrics']
            for arm in arms.values():
                delta, after = arm['delta'], arm['metrics']
                self.assertEqual(after['historical_role_hit'] - before['historical_role_hit'],
                                 delta['gained'] - delta['lost'])
                self.assertEqual(after['historical_role_predicted'] - before['historical_role_predicted'],
                                 delta['added'] - delta['removed'])
                self.assertEqual(after['predicate_f1'], before['predicate_f1'])
                self.assertEqual(after['argument_oracle_hit'], before['argument_oracle_hit'])
                self.assertEqual(after['factuality_accuracy'], before['factuality_accuracy'])

    def test_train_and_dev_are_the_only_reads_and_fingerprints_do_not_cross_families(self):
        from scripts import research_frame_v3 as loader

        observed = []
        read = loader.read_rows

        def limited(part):
            self.assertIn(part, ('train', 'dev'))
            observed.append(part)
            return read(part)

        with patch.object(loader, 'read_rows', limited):
            data = study.base.datasets()
            study.check_partitions(data)
        self.assertEqual(observed, ['train', 'dev'])
        first = data[0][0]
        with self.assertRaisesRegex(ValueError, 'family overlap'):
            study.check_partitions(([first], [first]))
        with self.assertRaisesRegex(ValueError, 'cross-family fingerprint'):
            study.check_partitions(([first, dict(first, family='another')], []))
        with self.assertRaisesRegex(ValueError, 'partition drift'):
            study.check_partitions((data[0][1:], data[1]))

    def test_both_levels_hold_out_whole_families_exactly_once(self):
        groups = np.repeat(np.arange(12), np.arange(1, 13))
        held = []
        for fit, test in study.split(groups):
            self.assertFalse(set(groups[fit]) & set(groups[test]))
            held.extend(test)
            for inner, cutoff in study.split(groups[fit]):
                self.assertFalse(set(groups[fit[inner]]) & set(groups[fit[cutoff]]))
                self.assertFalse(set(groups[test]) & set(groups[fit[cutoff]]))
        self.assertEqual(sorted(held), list(range(len(groups))))

    def test_replay_rejects_overlap_before_fitting_and_incomplete_coverage(self):
        row, out, _, _ = fixture()
        scene = study.describe(row['turns'], out)
        with patch.object(study, 'learn', return_value=({}, {})) as fit:
            with self.assertRaisesRegex(ValueError, 'prediction family overlap'):
                study.project_folds([row], [scene], ['move'], [scene], [out], [([0], [0])])
            with self.assertRaisesRegex(ValueError, 'repeated training'):
                study.project_folds([row], [scene], ['new'], [scene], [out], [([0, 0], [0])])
            with self.assertRaisesRegex(ValueError, 'invalid fold index'):
                study.project_folds([row], [scene], ['new'], [scene], [out], [([-1], [0])])
            with self.assertRaisesRegex(ValueError, 'misaligned inputs'):
                study.project_folds([row], [scene], ['new'], [], [out], [([0], [0])])
            fit.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'missing prediction'):
                study.project_folds([row], [scene], ['other'], [scene], [out], [])
            with self.assertRaisesRegex(ValueError, 'repeated prediction'):
                study.project_folds([row], [scene], ['other'], [({}, {}, {})], [out], [([0], [0, 0])])

    def test_crossed_labels_and_inputs_preserve_slot_weighting(self):
        row, _, edge, rival = fixture()
        predicate = edge[0]
        extra = (1, 0, 1)
        row['gold']['events'][0]['roles']['actor'] = [0, 4, 5]
        correct = (predicate, 'actor', (0, 4, 5))
        wrong = (extra, 'theme', rival)
        frames = {predicate: {'frame': 1}, extra: {'frame': 2}}
        links = {edge: {'slot': 1}, correct: {'slot': 2}, wrong: {'slot': 3}}
        rows = [dict(row, family=str(index)) for index in range(study.FOLDS)]
        scenes = [(frames, links, {})] * len(rows)
        for name in study.ENSEMBLES + study.MATCHED:
            samples, labels, groups = study.examples(rows, scenes, name)
            expected = [1, 0] if name == 'predicate' else (
                [1, 1, 0] if name.endswith('_predicate') else [0, 1, 0])
            self.assertEqual(labels.tolist(), expected * len(rows))
            self.assertEqual(groups.tolist(), [item['family'] for item in rows for _ in expected])
            self.assertEqual(samples[0], links[edge] if name.startswith('slot') else frames[predicate])
        with self.assertRaisesRegex(ValueError, 'insufficient supervision'):
            study.examples(rows[:1], scenes[:1], 'predicate')


class Veto(TestCase):
    def test_neighbors_need_three_families_not_repeated_rows_or_ties(self):
        groups = np.array([1, 1, 1, 2, 3, 4])
        positive = groups == 4
        distances = np.array([[.1, .1, .1, .4, .5, .3], [.1, .1, .1, .2, .3, .3],
                              [.1, .1, .1, .2, .3, .3 + 1e-11], [.1, .1, .1, .2, .25, .3]])
        self.assertEqual(study.nearest(distances, positive, groups).tolist(), [False, False, False, True])
        self.assertTrue(study.nearest(distances, positive, groups, distinct=False).all())
        for flags in (positive[:, None], positive.astype(int), ~np.ones_like(positive)):
            with self.assertRaises(ValueError):
                study.nearest(distances, flags, groups)
        for invalid in (np.nan, 2.01, -.01):
            distances[0, 0] = invalid
            with self.assertRaises(ValueError):
                study.nearest(distances, positive, groups)

    def test_cutoff_positives_never_expand_dictionary_or_veto_on_ties(self):
        samples = [{'value': 0}, {'value': 1}, {'value': 0, 'held_only': 100}, {'value': 1}]
        labels = np.array([0, 1, 1, 0])
        fit = np.array([0, 1])
        model = study.Margin.fit(samples, labels, fit, [2])
        self.assertNotIn('held_only', model.encoding.vocabulary_)
        self.assertLess(model.cutoff, 0.)
        self.assertEqual(model.cutoff, model.score(samples[:1])[0])
        self.assertEqual(study.Margin.fit(samples, labels, fit, [3]).cutoff, -np.inf)
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            study.Margin.fit(samples, labels, fit, [1])
        with patch.object(model.classifier, 'decision_function', return_value=np.array([np.nan])):
            with self.assertRaisesRegex(ValueError, 'invalid margin'):
                model.score(samples[:1])

    def test_strict_guard_and_swap_precedence(self):
        _, _, edge, rival = fixture()
        sample = {'value': 0}
        model = study.Margin.fit([sample, {'value': 1}], np.array([0, 1]), [0, 1], None)
        scene = ({edge[0]: sample}, {edge: sample}, {edge: rival})
        models = {name: (model, [model] * study.FOLDS) for name in study.ENSEMBLES}
        models.update({name: (model, []) for name in study.MATCHED})
        models['neighbors'] = (np.array([[1.]]), np.array([True]), np.array([1]))
        edits = study.decisions(scene, models)
        self.assertEqual(edits['predicate_guard'], {edge: None})
        self.assertEqual(edits['guard_swap'], {edge: rival})
        self.assertFalse(edits['intersection'])
        model.cutoff = model.score([sample])[0]
        edits = study.decisions(scene, models)
        self.assertEqual(edits['slot_vote'], {edge: None})
        self.assertFalse(edits['slot_guard'])
        self.assertFalse(edits['predicate_guard'])
        models['slot'] = model, []
        with self.assertRaisesRegex(ValueError, 'missing fold'):
            study.decisions(scene, models)
        with self.assertRaisesRegex(ValueError, 'unavailable swap'):
            study.decisions(({}, {}, {edge: rival}), {})

    def test_repair_bound_and_status_cost_are_scored_not_fed_back(self):
        row, output, edge, rival = fixture()
        original = deepcopy(output)
        frames, links, _ = study.describe(row['turns'], output)
        self.assertEqual(set(links), {edge})
        scene = frames, links, {edge: rival}
        ceiling = study.opportunity([row], [output], [scene])['keep_drop_swap']
        self.assertEqual((ceiling['editable_fp'], ceiling['repairable'], ceiling['best_hit']), (1, 1, 1))
        repaired = study.slots.project(output, scene[2])
        result = study.profile([row], [output], [repaired])
        self.assertEqual(result['delta']['gained'], 1)
        self.assertEqual(result['delta']['lost'], 0)
        self.assertEqual(result['delta']['local_removed'], 0)
        self.assertEqual(result['removed_by_reason']['bad_role'], 1)
        self.assertEqual(result['status_delta']['matched_lost'], 1)
        self.assertEqual(result['metrics']['factuality_accuracy'], 1.)
        self.assertEqual(result['metrics']['strict_complete_event_accuracy'], 1.)
        self.assertEqual(result['joint_exact'], dict(targets=1, before=0, after=0, lost=0, gained=0))
        self.assertEqual(result['history_families'], dict(edited=1, gained=1, lost=0))
        self.assertEqual(output, original)
        self.assertFalse(study.decisions(({}, {}, {}), {})['swap'])
        repaired['argument_candidates'] = repaired['argument_candidates'][1:]
        with self.assertRaisesRegex(ValueError, 'candidate drift'):
            study.profile([row], [output], [repaired])

    def test_reject_unoffered_repair_and_unsafe_history_upgrade(self):
        row, output, edge, rival = fixture()
        frames, links, _ = study.describe(row['turns'], output)
        for bad in (edge[2], (0, 2, 3), (1, 0, 1)):
            with self.assertRaisesRegex(ValueError, 'invalid repair bound'):
                study.opportunity([row], [output], [(frames, links, {edge: bad})])
        for change, reason in ((dict(source='reported'), 'claim drift'),
                               (dict(unresolved=False), 'unsafe projected edit'),
                               (dict(status='asserted'), 'unsafe projected edit')):
            repaired = study.slots.project(output, {edge: rival})
            repaired['events'][0].update(change)
            with self.assertRaisesRegex(ValueError, reason):
                study.profile([row], [output], [repaired])

    def test_exact_match_requires_source_evidence_and_status_when_annotated(self):
        row, output, edge, rival = fixture()
        gold = row['gold']['events'][0]
        event = study.slots.project(output, {edge: rival})['events'][0]
        self.assertFalse(study.joint_match(event, gold))
        event.update(status='asserted')
        self.assertTrue(study.joint_match(event, gold))
        gold.update(source='speaker', source_span=[1, 0, 1])
        self.assertFalse(study.joint_match(event, gold))
        self.assertTrue(study.joint_match(dict(event, source_span=gold['source_span']), gold))
