"""Synthetic integrity tests and a second scorer on the archived projection."""
from copy import deepcopy
import json
from unittest import TestCase, skipUnless

from scripts import audit_peer73 as audit


class Controls(TestCase):
    def test_anchors(self):
        rows = audit.read()
        self.assertEqual(36, len(rows))
        self.assertEqual(36, len({r[0] for r in rows}))
        self.assertEqual(26, sum(len(audit.gold(r)[1]) for r in rows))
        self.assertEqual(221, sum(len(r[3]) for r in rows))
        self.assertEqual(9, sum(not audit.dialogue(r, 'original')[1] for r in rows))
        self.assertEqual([20, 20, 50, 50], sorted(len(r[3]) for r in rows if r[1] == 'long'))

    def test_pair_is_bound_before_append(self):
        row = ['unit', 'example', 'AB', ['🔥你喝水了吗？', '喝了。'], '喝', {'actor': [0, '你']}]
        self.assertEqual(audit.gold(row), ((1, 0, 1), {((1, 0, 1), 'actor', (0, 2, 3))}))
        for v, speakers, pair in [('original', 'AB', 'AB'), ('renamed', 'XY', 'XY'), ('appended', 'ABD', 'AB')]:
            turns, dyad = audit.dialogue(row, v)
            self.assertEqual(''.join(t['speaker'] for t in turns), speakers)
            self.assertEqual(dyad, frozenset(pair))
        row[3][0] = '你喝你的。'
        with self.assertRaises(ValueError):
            audit.gold(row)

    def test_group_never_gets_pair(self):
        for r in audit.read():
            if 'C' in r[2]:
                for v in audit.VARIANTS:
                    self.assertIsNone(audit.dialogue(r, v)[1])


class Faults(TestCase):
    def setUp(self):
        self.row = ['unit', 'example', 'AB', ['🌱你种的菜呢？', '吃了。'], '吃', {'actor': [0, '你']}]
        self.turns = audit.dialogue(self.row, 'original')[0]
        self.p = [1, 0, 1]
        self.link = dict(role='actor', span=[0, 2, 3])
        self.edge = dict(self.link, predicate=self.p)
        self.view = dict(events=[dict(predicate=self.p, arguments=[self.link], unresolved=True,
                                     status='unknown', memory_eligible=False)],
                         candidates=[dict(predicate=self.p)], argument_candidates=[self.edge],
                         triples=[self.edge], diagnostics={})
        self.before = dict(self.view, events=[], triples=[])

    def test_geometry_and_support(self):
        audit.inspect(self.turns, self.view, self.before)
        for bad in [[0, 1, 3], [0, True, 3], [0, 0, 0], [1, 0, 19], [2, 0, 1]]:
            with self.assertRaises(ValueError):
                audit.span(self.turns, bad)
        for field in ('argument_candidates', 'triples', 'events'):
            for n in (0, 2):
                v = dict(self.view, **{field: self.view[field] * n})
                with self.assertRaises(ValueError):
                    audit.inspect(self.turns, v)

    def test_safety(self):
        with self.assertRaisesRegex(ValueError, 'removed'):
            audit.inspect(self.turns, self.before, self.view)
        for field, fault in [('memory_eligible', True), ('status', 'asserted'), ('unresolved', False)]:
            v = deepcopy(self.view)
            v['events'][0][field] = fault
            with self.assertRaisesRegex(ValueError, 'unprotected'):
                audit.inspect(self.turns, v, self.before)
        with self.assertRaisesRegex(ValueError, 'projection fields'):
            audit.inspect(self.turns, dict(self.view, consumer_views={}), self.before)

    def test_all_missing_buckets(self):
        before = audit.inspect(self.turns, self.before)
        after = audit.inspect(self.turns, self.view)
        obs = audit.observations(after, before, 1)
        self.assertEqual(1, audit.evaluate(self.row, obs)[0]['hit'])
        for field, bucket in [('selected', 'wrong_choice'), ('offered', 'no_argument'),
                              ('predicates', 'rejected'), ('candidates', 'no_candidate')]:
            obs[field] = []
            self.assertEqual(1, audit.evaluate(self.row, obs)[0][bucket])

    def test_wrong_predicate_and_empty_target(self):
        after = audit.inspect(self.turns, self.view)
        obs = audit.observations(after, after, 1)
        self.row[4] = '吃了'
        counts = audit.evaluate(self.row, obs)[0]
        self.assertEqual((0, 1, 1), (counts['hit'], counts['predicted'], counts['no_candidate']))
        self.row[4:] = [None, {}]
        self.assertEqual(1, audit.evaluate(self.row, obs)[0]['negative_fp'])


@skipUnless(audit.RESULT.exists(), 'pre-measurement')
class Archive(TestCase):
    def setUp(self):
        self.data = json.loads(audit.RESULT.read_bytes())
        self.rows = audit.read()

    def test_verify_and_corruption(self):
        summary = audit.verify(self.rows, self.data)
        self.assertEqual([108, 108, 27], [summary['timing'][a]['calls'] for a in audit.ARMS])
        self.data['summary']['groups']['all/base']['hit'] += 1
        with self.assertRaisesRegex(ValueError, 'changed summary'):
            audit.verify(self.rows, self.data)
        self.data['rows'].pop(self.rows[0][0])
        with self.assertRaisesRegex(ValueError, 'corrupt record'):
            audit.verify(self.rows, self.data)

    def test_reconstruct_anchors_and_cross_check_frozen_scorer(self):
        from s90_lanes.eval.api import score_all

        rows = []
        for name, group, people, lines, word, roles in self.rows:
            def loc(t, token):
                b = lines[t].encode('utf-16-le')
                v = token.encode('utf-16-le')
                i, = [i for i in range(0, len(b), 2) if b.startswith(v, i)]
                return [t, i//2, (i+len(v))//2]

            events = [] if not word else [dict(predicate=loc(len(lines)-1, word),
                                               roles={k: loc(*v) for k, v in roles.items()})]
            rows.append(dict(id=name, domain=group, gold=dict(events=events),
                             turns=[dict(speaker=s, text=t) for s, t in zip(people, lines, strict=True)]))
        for arm in audit.ARMS:
            views = []
            for r in rows:
                x = self.data['rows'][r['id']]['original'][arm]
                events = [dict(predicate=p, arguments=[dict(role=k, span=s)
                          for q, k, s in x['selected'] if q == p]) for p in x['predicates']]
                views.append(dict(events=events, candidates=x['candidates'],
                                  argument_candidates=[dict(predicate=p, role=k, span=s)
                                                       for p, k, s in x['offered']]))
            result = score_all(rows, views)
            for group, score in [('all', result), *result['by_domain'].items()]:
                counts = self.data['summary']['groups'][group+'/'+arm]
                for key in ('hit', 'predicted', 'gold', 'precision', 'recall', 'f1'):
                    self.assertEqual(score['historical_role_'+key], counts[key])
                for role in audit.SLOTS:
                    for key in ('hit', 'predicted', 'gold'):
                        self.assertEqual(score['by_role'][role][key], counts[role+'_'+key])
                for key in ('predicate_hit', 'predicate_predicted', 'predicate_gold'):
                    self.assertEqual(score[key], counts[key])
                for key, value in score['role_misses'].items():
                    self.assertEqual(value, counts['rejected' if key == 'not_selected' else key])
                self.assertEqual(score['predicate_candidates_hit'], counts['candidate_hit'])
                self.assertEqual(score['argument_oracle_hit'], counts['oracle_hit'])
