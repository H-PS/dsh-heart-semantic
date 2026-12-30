"""Checks for the independent PEER73 archive reader; no runtime inference."""

from copy import deepcopy
from hashlib import sha256
from unittest import TestCase

from scripts import recount_peer73 as reader


class Coordinates(TestCase):
    def setUp(self):
        self.lines = ['🌱你种花。', '种了。']
        self.offsets = list(map(reader.boundaries, self.lines))
        self.pred = [1, 0, 1]
        self.edge = [self.pred, 'actor', [0, 2, 3]]
        self.obs = dict(candidates=[self.pred], predicates=[self.pred], offered=[self.edge],
                        selected=[self.edge], edits=[])

    def test_utf16_and_unique_anchors(self):
        pred, truth = reader.targets(self.lines, '种', {'actor': [0, '你']}, self.offsets)
        self.assertEqual(truth, {((1, 0, 1), 'actor', (0, 2, 3))})
        self.assertEqual(reader.score(pred, truth, reader.terminal(self.obs, self.offsets))['hit'], 1)
        for bad in ([0, 1, 3], [0, 2, 2], [0, True, 3], [0, 2, 9], [1, 0, 1]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                edges = [[self.pred, 'actor', bad]]
                reader.terminal(dict(self.obs, offered=edges, selected=edges), self.offsets)
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            reader.targets(['种种种'], '种种', {}, [reader.boundaries('种种种')])

    def test_pool_and_edit_replay(self):
        baseline = reader.terminal(dict(self.obs, selected=[], offered=[]), self.offsets)
        edit = [self.pred, [], [self.edge]]
        projected = reader.terminal(dict(self.obs, edits=[edit]), self.offsets, baseline)
        self.assertEqual(len(projected.selected), 1)
        for patch, reason in [({'edits': []}, 'edit replay'), ({'offered': []}, 'unsupported'),
                              ({'selected': [self.edge] * 2}, 'duplicate'),
                              ({'edits': [[self.pred, None, [self.edge]]]}, 'prior predicate')]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                reader.terminal({**self.obs, 'edits': [edit], **patch}, self.offsets, baseline)

    def test_miss_priority_and_negative_trajectory(self):
        pred, truth = reader.targets(self.lines, '种', {'actor': [0, '你']}, self.offsets)
        state = reader.terminal(self.obs, self.offsets)
        for field, reason in [('selected', 'wrong_choice'), ('offered', 'no_argument'),
                              ('predicates', 'rejected'), ('candidates', 'no_candidate')]:
            state = state._replace(**{field: set()})
            counts = reader.score(pred, truth, state)
            self.assertEqual(counts[reason], 1)
            self.assertEqual(sum(counts[key] for key in reader.MISSES), 1)
        other = (1, 1, 2)
        edges = {(other, role, (0, 2, 3)) for role in reader.SLOTS}
        wrong = reader.Terminal({other}, {other}, edges, edges)
        self.assertEqual(reader.score(pred, truth, wrong)['hit'], 0)
        counts = reader.score(None, set(), wrong)
        self.assertEqual((counts['predicted'], counts['negative_fp']), (2, 1))


class Archive(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controls = reader.load('PEER73-controls.json', reader.CONTROL_SHA)
        cls.data = reader.load('PEER73-results.json', reader.RESULT_SHA)

    def test_frozen_summary_and_call_denominators(self):
        result = reader.recount(self.controls, self.data)
        self.assertEqual(len(result['groups']), 18)
        self.assertEqual([result['timing'][arm]['calls'] for arm in reader.ARMS], [108, 108, 27])
        self.assertEqual(result['slices']['dyad/unbound']['rows'], 27)
        self.assertEqual(result['slices']['multi/project']['rows'], 9)
        for counts in result['groups'].values():
            self.assertEqual(counts['gold'] - counts['hit'], sum(counts[key] for key in reader.MISSES))
            self.assertEqual(counts['hit'], counts['actor_hit'] + counts['theme_hit'])

    def test_rejects_corrupt_input_and_summary(self):
        for field, reason in [('scripts', 'freeze'), ('config', 'freeze'), ('rows', 'rows digest')]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                reader.recount(self.controls, {**self.data, field: {}})
        for field in ('groups', 'changes', 'timing'):
            changed = {**self.data['summary'], field: {}}
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'summary mismatch'):
                reader.recount(self.controls, dict(self.data, summary=changed))

    def test_rehashed_group_alias_must_still_match(self):
        data = deepcopy(self.data)
        name = next(row[0] for row in self.controls if 'C' in row[2])
        data['rows'][name]['original']['unbound']['time']['cpu'] += 1
        data['digest'] = sha256(reader.canonical(data['rows'])).hexdigest()
        with self.assertRaisesRegex(ValueError, 'group reuse'):
            reader.recount(self.controls, data)

    def test_nearest_rank(self):
        samples = [dict(cpu=step * 1_000_000, wall=500_000) for step in range(20, 0, -1)]
        result = reader.timing(samples)
        self.assertEqual(result['cpu_ms'], [10, 19, 20])
        self.assertEqual(result['wall_per_sec'], 2000)
        with self.assertRaisesRegex(ValueError, 'clock'):
            reader.timing([dict(cpu=0, wall=1)])
