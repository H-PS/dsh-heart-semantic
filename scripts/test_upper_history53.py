"""Synthetic tests for exact maxima and attribution of unselected history."""
from unittest import TestCase
from unittest.mock import patch

from scripts import upper_history53 as audit
from scripts.test_history48_probe import argument, candidate, context


class BoundTests(TestCase):
    def test_optimal_subset_and_fixed_locals(self):
        p = (2, 0, 1)
        actor = (p, 'actor', (0, 1, 5))
        theme = (p, 'theme', (0, 1, 3))
        time = (p, 'time', (0, 3, 5))
        feel = (p, 'experiencer', (1, 1, 3))
        local = (p, 'actor', (2, 1, 2))
        group = {actor, theme, time, feel}
        self.assertEqual(audit.maximum(group), 3)
        self.assertEqual(audit.maximum(group, [local]), 2)
        self.assertEqual(audit.maximum([actor, feel]), 1)
        report = audit.bounds(group, group, {local}, {p})
        self.assertEqual((report['pool'], report['selected_history'], report['keep_local']), (4, 3, 2))
        self.assertEqual(audit.bounds(group, group, set(), set())['selected_history'], 0)
        for options, fixed in (([actor, actor], []), ([], [actor, feel]), ([actor], [((3, 1, 2), *theme[1:])])):
            with self.assertRaises(ValueError):
                audit.maximum(options, fixed)

    def test_source_geometry_and_lost_slot(self):
        s = (1, 2, 4)
        for other, relation in [((1, 1, 3), 'crossing'), ((1, 2, 5), 'nested'), ((1, 2, 4), 'exact'),
                                ((0, 2, 4), 'disjoint'), ((1, 4, 5), 'disjoint')]:
            self.assertEqual(audit.relation(s, [other]), relation)
        p = (2, 1, 2)
        target = (p, 'actor', s)
        for rival, category in [((p, 'theme', s), 'vacant_overlap'), ((p, 'experiencer', s), 'history:wrong_role'),
                                ((p, 'actor', (0, 2, 4)), 'history:wrong_turn'),
                                ((p, 'actor', (2, 0, 1)), 'local')]:
            self.assertEqual(audit.lost_choice(target, {rival}), category)

    def test_rejected_frame_replay_separates_thresholds_and_orthogonal_veto(self):
        p, q, r, v = ((1, a, b) for a, b in ((0, 2), (0, 1), (2, 3), (3, 4)))
        turns = [dict(text='买🍐', speaker='A'), dict(text='订购寄回', speaker='A')]
        out = dict(events=[dict(predicate=p, arguments=[])],
                   candidates=[dict(predicate=x, confidence=c) for x, c in ((p, .8), (q, .3), (r, .49), (v, .55))],
                   argument_candidates=[dict(argument(1, score=.8), predicate=x) for x in (q, r)],
                   diagnostics=dict(rejected_predicates=[dict(predicate=x, reason='below_joint_threshold', confidence=c)
                                                         for x, c in ((q, .46), (r, .5892), (v, .451))]))
        frames, gates = audit.replay_slots(turns, out)
        self.assertEqual(gates, {q: 'both', r: 'predicate_only', v: 'frame_only'})
        self.assertEqual(audit.activation(frames, gates)['history_without_overlap'], {p, r})
        self.assertEqual(audit.activation(frames, gates)['history_any'], {p, q, r})
        out['candidates'].append(out['candidates'][0])
        with self.assertRaisesRegex(ValueError, 'duplicate predicate'):
            audit.replay_slots(turns, out)
        out['candidates'].pop()
        out['diagnostics']['rejected_predicates'][0]['confidence'] = .4
        with self.assertRaisesRegex(ValueError, 'replay drift'):
            audit.replay_slots(turns, out)

    def test_eligibility_cannot_modify_source_pool_or_bypass_revision(self):
        turns = [dict(text='买🍐', speaker='A'), dict(text='送她', speaker='A')]
        data = (turns, [candidate(0), candidate(1)], [], context(2))
        wanted = {((1, 0, 1), 'theme', (0, 1, 3))}
        self.assertEqual(audit.eligibility(data, wanted), wanted)
        data[-1]['revisions'].append(dict(predicate=[0, 0, 1]))
        self.assertEqual(audit.eligibility(data, wanted), set())
        self.assertEqual(data[2], [])
        with patch.object(audit, 'SHA', 'changed'), self.assertRaisesRegex(ValueError, 'reference'):
            audit.experiment()
