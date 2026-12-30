from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import study_subject41 as study
from s90_integrated.schema import validate_span
from s90_lanes.argument import subject


class SubjectStudy(TestCase):
    def test_training_never_uses_missing_predicates_or_other_roles(self):
        row = next(study.supplemental())
        event = row['gold']['events'][0]
        groups = list(study.training([row]))
        self.assertEqual(sum(label for group in groups for _, label in group), 1)
        event['roles'] = {'theme': [0, 0, 2]}
        self.assertFalse(any(label for group in study.training([row]) for _, label in group))
        with patch.object(study, 'predict_engine_candidates', return_value=[]):
            self.assertEqual(list(study.training([row])), [])

    def test_pair_deltas_are_symmetric_and_scoped_to_each_predicate(self):
        groups = [[({'left': 1}, 1), ({'right': 1}, 0)], [({'other': 1}, 0)]]
        with patch.object(study, 'fit', return_value={}) as fit:
            _, stats = study.train(groups, True)
        self.assertEqual(stats, dict(groups=2, vectors=5, positive=2))
        vectors, labels = fit.call_args.args
        self.assertEqual(labels, [1, 1, 0, 0, 0])
        self.assertEqual(vectors[1:3], [{'left': 1, 'right': -1}, {'left': -1, 'right': 1}])
        with self.assertRaises(ValueError):
            study.train(groups[1:], True)

    def test_geometry_caps_and_unchanged_history(self):
        turns = [dict(speaker='guest', text='小高'), dict(speaker='user', text='🙂我看见他害怕了。')]
        predicate = [1, 6, 8]
        candidates = [dict(span=predicate, evidence=[]), dict(span=[1, 3, 5], evidence=[])]
        links = [dict(role='actor', predicate=predicate, span=[0, 0, 2], confidence=.9, evidence=[])]
        links += [dict(role='experiencer', predicate=predicate, span=[1, left, right],
                       confidence=.5, evidence=[]) for left in range(2, 6) for right in range(left + 1, 7)]
        old = deepcopy((turns, candidates, links))
        output = subject.rerank(turns, candidates, links, {'bias': 0, 'adjacent': 1, 'animate': 1})
        self.assertEqual((turns, candidates, links), old)
        self.assertIn(links[0], output)
        local = [item for item in output if item['role'] == 'experiencer']
        self.assertEqual(len(local), 4)
        self.assertEqual(local[0]['span'], [1, 5, 6])
        for item in local:
            validate_span(item['span'], turns)
            self.assertIn(subject.MARKER, item['evidence'])

    def test_pre_cap_rerank_even_without_new_spans(self):
        turns = [dict(speaker='user', text='🙂他们和她害怕')]
        predicate = [0, 6, 8]
        options = [dict(role='experiencer', span=[0, left, left + 1], predicate=predicate,
                        confidence=.99, evidence=[]) for left in range(2, 5)]
        options.append(dict(options[0], span=[0, 2, 4]))
        options.append(dict(options[0], span=[0, 5, 6], confidence=.01))
        with patch.object(study.link, 'scored_links', side_effect=lambda *a, **k: iter(options)):
            args = turns, [dict(span=predicate, evidence=[])], [], {}
            self.assertNotIn([0, 5, 6], [a['span'] for a in study.link.refine(*args)])
            result = study.link.refine(*args, state_model={'bias': -1, 'adjacent': 2}, expand_subjects=False)
        self.assertEqual(len(result), 4)
        self.assertEqual(result[0]['span'], [0, 5, 6])
        self.assertIn(subject.STATE_MARKER, result[0]['evidence'])
        self.assertEqual(options[-1]['confidence'], .01)

    def test_only_active_states_can_seed_an_empty_pool(self):
        turns = [dict(speaker='user', text='🎡我说她很担心')]
        predicate = [0, 6, 8]
        model = {'bias': 0, 'compatible': 1}
        action = dict(span=[0, 3, 4], evidence=[])
        active = dict(span=predicate, evidence=[])
        for c in (action, dict(active, evidence=['fusion:alternative'])):
            self.assertEqual(subject.rerank(turns, [c], [], model, states_only=True), [])
        result = subject.rerank(turns, [action, active], [], model, states_only=True)
        self.assertIn([0, 4, 5], [a['span'] for a in result])
        for item in result:
            validate_span(item['span'], turns)
            self.assertEqual(item['predicate'], predicate)
            self.assertEqual(item['role'], 'experiencer')
        self.assertFalse(subject.rerank(turns, [active], [], model, states_only=True, expand=False))
