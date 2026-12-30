"""Synthetic public contract stubs only. Do not import a predictor here."""
from copy import deepcopy
import json
import unittest

if __package__:
    from . import audit_speaker84 as audit
else:
    import audit_speaker84 as audit


CASES = audit.controls()
INDEX = {c.name: c for c in CASES}


def sample(case, *args, status='possible', **fields):
    frame = dict(predicate=case.predicate, status=status, arguments=list(args), **fields)
    return dict(schema='heart.semantic.v1', events=[frame], candidates=[dict(span=case.predicate)],
                argument_candidates=[dict(predicate=case.predicate, role=case.role, span=x) for x in case.accept],
                triples=[], entities=[], diagnostics={})


def score(case, data):
    return audit.classify(case, audit.projection(case, data))


class Slots(unittest.TestCase):
    def setUp(self):
        self.case = INDEX['doors/a']
        self.right = dict(role='actor', span=(0, 2, 3))
        self.wrong = dict(role='actor', span=(1, 0, 1))

    def test_valid_utf16_and_wrong_literals(self):
        turns = (('x', '🥕阿𠮷'),)
        self.assertEqual(audit.span([0, 2, 5, '阿𠮷'], turns, gold=True), (0, 2, 5))
        for bad in ([0, 1, 2], [0, 2, 4], [0, 2, 2], [0, 1, 7], [0, -1, 2],
                    [False, 0, 2], [0, 0., 2], [1, 0, 1], [0], [0, 0, 2, '🍓']):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                audit.span(bad, turns, gold=len(bad) == 4)

    def test_dedup_union_and_unresolved_exposure(self):
        c = self.case
        data = sample(c, self.right, self.right, status='unknown')
        data['events'] += sample(c, self.wrong, status='not_asserted', unresolved=True)['events']
        counts = score(c, data)
        self.assertEqual([counts[k] for k in ('history', 'correct', 'incorrect', 'mixed', 'wrong_anchor',
                         'wrong_decided', 'strict', 'hit', 'bucket_reachable_wrong')], [2,1,1,1,1,0,0,1,1])
        data['events'][1]['unresolved'] = False
        self.assertEqual(score(c, data)['wrong_decided'], 1)
        data['events'][1]['status'] = 'rejected'
        self.assertEqual(score(c, data)['strict'], 1)

    def test_reachability_and_bucket_precedence(self):
        c = self.case
        data = sample(c, self.right)
        data.update(candidates=[], argument_candidates=[])
        self.assertEqual(score(c, data)['bucket_strict'], 1)
        data['events'].clear()
        self.assertEqual(score(c, data)['bucket_no_predicate'], 1)
        data['candidates'] = [dict(predicate=c.predicate)]
        self.assertEqual(score(c, data)['bucket_no_frame'], 1)
        data['events'] = sample(c, self.wrong)['events']
        self.assertEqual(score(c, data)['bucket_no_argument'], 1)
        data['argument_candidates'] = sample(c)['argument_candidates']
        self.assertEqual(score(c, data)['bucket_reachable_wrong'], 1)
        data['events'][0]['arguments'] = [dict(self.right, unresolved=True)]
        counts = score(c, data)
        self.assertEqual([counts[k] for k in ('bucket_reachable_unresolved', 'unresolved_only',
                                               'abstain', 'no_decision')], [1,1,0,1])
        data['events'][0]['arguments'] = []
        self.assertEqual(score(c, data)['bucket_reachable_abstention'], 1)

    def test_exact_keys_not_same_text_and_no_promoting_final_or_triples(self):
        c = self.case
        data = sample(c, dict(self.right, role='theme'), dict(self.right, status='candidate'))
        data['argument_candidates'][0]['role'] = 'recipient'
        data['triples'] = [dict(self.right, predicate=c.predicate)]
        counts = score(c, data)
        self.assertEqual((counts['argument'], counts['abstain_missing_role']), (0, 1))
        data['events'][0]['predicate'] = [3, 2, 4]
        self.assertEqual(score(c, data)['abstain_absent'], 1)
        data = sample(c, self.right)
        data['candidates'] = []
        counts = score(c, data)
        self.assertEqual((counts['joint'], counts['argument'], counts['hit']), (0, 1, 1))

    def test_useless_candidate_does_not_bind(self):
        c = INDEX['bill/b']
        arg = dict(role=c.role, span=c.local)
        data = sample(c, dict(arg, unresolved=True))
        data['argument_candidates'] = [dict(self.right, predicate=c.predicate)]
        counts = score(c, data)
        self.assertEqual([counts[k] for k in ('passed', 'pool_forbidden', 'forbidden_empty',
                                                'abstain_local_only', 'local_hit', 'local_decided')], [0,1,1,1,1,0])
        data['events'][0]['arguments'] = [arg]
        self.assertTrue(score(c, data)['passed'])
        data['events'][0]['arguments'].append(dict(self.right, unresolved=True))
        self.assertTrue(score(c, data)['forbidden_wrong'])
        self.assertFalse(score(c, data)['passed'])

    def test_risk_checks_all_frames_and_unobserved(self):
        c = INDEX['kiln/a']
        arg = dict(role=c.role, span=next(iter(c.accept)))
        data = sample(c, arg, source='reported', subject_is_self=False, memory_eligible=False)
        self.assertEqual(score(c, data)['passed'], 1)
        data['events'].append(dict(data['events'][0], source='speaker', memory_eligible=True))
        counts = score(c, data)
        self.assertEqual((counts['passed'], counts['no_self_violation'], counts['no_memory_violation']), (0,1,1))
        data['events'].clear()
        counts = score(c, data)
        self.assertEqual((counts['no_self_unobservable'], counts['no_memory_unobservable']), (1,1))
        c = INDEX['prize/b']
        for status, fact in [('asserted','unknown'), ('possible','asserted')]:
            data = sample(c, status=status, factuality=fact, memory_eligible=False)
            self.assertEqual(score(c, data)['no_assert_violation'], 1)
        self.assertEqual(score(c, sample(c))['no_assert_unobservable'], 1)

    def test_glyph_expects_no_frame(self):
        c = INDEX['chalk/b']
        data = sample(c, status='candidate')
        counts = score(c, data)
        self.assertEqual((counts['passed'], counts['predicate'], counts['no_memory_inapplicable']), (1,0,1))
        self.assertEqual(score(c, sample(c, memory_eligible=False))['no_event_violation'], 1)

    def test_replay_refuses_contradictions(self):
        c = INDEX['chalk/b']
        row = audit.projection(c, sample(c, status='rejected'))
        row['risks']['no_memory'] = 'clear'
        with self.assertRaisesRegex(ValueError, 'frame/risk mismatch'):
            audit.classify(c, row)
        row = audit.projection(self.case, sample(self.case, self.right))
        row['final'] *= 2
        with self.assertRaisesRegex(ValueError, 'noncanonical'):
            audit.classify(self.case, row)

    def test_invalid_predictions_stop_even_when_off_target(self):
        c = self.case
        for change in (dict(schema='other'), dict(diagnostics={'errors': {'joint': 'failure'}}),
                       dict(candidates=[dict(span=[0, 1, 2])]), dict(events=None),
                       dict(events=[dict(predicate=[0,2,3], status='candidate', arguments=[self.wrong])]),
                       dict(argument_candidates=[dict(self.right, predicate=[0,1,2])])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.projection(c, dict(sample(c), **change))

    def test_missing_predictions_do_not_pass_as_abstentions(self):
        with self.assertRaises(ValueError):
            audit.summarize(CASES, [])

        def mutation(turns):
            turns.pop()
            return sample(self.case)

        with self.assertRaisesRegex(ValueError, 'mutation'):
            audit.evaluate(CASES, mutation)
        with self.assertRaises(ZeroDivisionError):
            audit.evaluate(CASES, lambda turns: 1 / 0)

    def test_all_correct_and_complete_recount(self):
        sent = []

        def stub(turns):
            c = CASES[len(sent)]
            self.assertEqual(turns, [dict(speaker=s, text=t) for s, t in c.turns])
            sent.append(turns)
            args = [dict(role=c.role, span=value) for value in c.accept]
            if c.local:
                args.append(dict(role=c.role, span=c.local))
            data = sample(c, *args, factuality='possible', source='reported',
                          memory_eligible=False, subject_is_self=False)
            if 'no_event' in c.risks:
                data['events'].clear()
            return data

        result = audit.evaluate(CASES, stub)
        self.assertEqual(len({id(turns) for turns in sent}), 34)
        replay = json.loads(json.dumps(result))['cases']
        self.assertEqual(audit.summarize(CASES, replay), result['summary'])
        counts = result['summary']['all']['counts']
        self.assertEqual([counts[k] for k in ('passed', 'strict', 'predicate', 'pairs_passed', 'local_decided')],
                         [34,27,33,17,3])
        self.assertEqual(result['summary']['length/50']['rates']['forbidden_wrong'], None)
        self.assertEqual(result['summary']['tag/speaker']['counts']['pairs'], 6)
        self.assertGreater(counts['correct'], counts['strict'])
        self.assertNotIn(CASES[0].turns[0][1], json.dumps(result, ensure_ascii=False))
        replay[0]['final'] = []
        with self.assertRaises(ValueError):
            audit.summarize(CASES, replay)

    def test_all_abstain_and_empty_precision(self):
        def empty(_):
            return dict(sample(self.case), events=[], candidates=[], argument_candidates=[])

        report = audit.evaluate(CASES, empty)['summary']['all']
        self.assertIsNone(report['rates']['correct'])
        self.assertIsNone(report['rates']['incorrect'])
        self.assertEqual(report['rates']['required_abstain'], 1)
        self.assertEqual(report['rates']['forbidden_empty'], 1)
        self.assertEqual(report['counts']['passed'], 1)
        self.assertEqual(report['counts']['pairs_passed'], 0)

    def test_precision_counts_spans_not_cases(self):
        c = INDEX['trains/a']
        data = sample(c, *(dict(role=c.role, span=x) for x in c.accept | c.wrong))
        f = INDEX['doorway/b']
        wrong = sample(f, dict(role=f.role, span=next(iter(f.wrong))))
        rows = [audit.projection(c, data), audit.projection(f, wrong)]
        costs = audit.summarize([c, f], deepcopy(rows))['all']
        self.assertEqual((costs['counts']['hit'], costs['counts']['strict']), (1,0))
        self.assertEqual((costs['rates']['correct'], costs['rates']['incorrect']), (.5,.5))


if __name__ == '__main__':
    unittest.main()
