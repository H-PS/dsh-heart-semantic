from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import recount_selector45 as audit


def output(*frames):
    pred = [[0, 2, 3], [1, 0, 1], [1, 1, 2]]
    result = dict(events=[], triples=[], argument_candidates=[], engine_version='sim',
                  candidates=[dict(predicate=p, kind='explicit') for p in pred])
    for index, arguments in frames:
        entry = dict(predicate=pred[index], arguments=[])
        result['events'].append(entry)
        for role, span in arguments.items():
            entry['arguments'].append(dict(role=role, span=span))
            result['triples'].append(dict(predicate=pred[index], role=role, span=span))
    result['argument_candidates'] = deepcopy(result['triples'])
    return result


class Recount(TestCase):
    def setUp(self):
        self.name = [0, 0, 2]
        self.row = dict(id='one', family='daily-1', domain='daily',
                        turns=[dict(text='🌱走', speaker='A'), dict(text='回家', speaker='B')],
                        gold=dict(events=[dict(predicate=[0, 2, 3], roles={}),
                                          dict(predicate=[1, 0, 1], roles={'theme': self.name})]))
        self.perfect = output((0, {}), (1, {'theme': self.name}))

    def test_history_loss_on_same_predicate_and_spurious_event(self):
        changed = output((0, {}), (1, {'theme': [1, 1, 2]}), (2, {}))
        c = audit.score_pair(self.row, changed, self.perfect)
        self.assertEqual((c['turns_lost'], c['turns_recovered'], c['correct_turns']), (1, 0, 1))
        self.assertEqual((c['nonempty_lost'], c['correct_nonempty_turns']), (1, 1))
        self.assertEqual((c['historical_role_lost'], c['role_loss_same_predicate']), (1, 1))
        self.assertEqual((c['role_added_fp'], c['predicate_added_fp'], c['strict_lost']), (1, 1, 1))

    def test_extra_role_invalidates_strict_only(self):
        changed = output((0, {}), (1, {'theme': self.name, 'actor': self.name}))
        c = audit.score_pair(self.row, changed, self.perfect)
        self.assertEqual((c['complete'], c['strict'], c['historical_role_added_fp']), (2, 1, 1))

    def test_no_output_and_negative_dialogue_are_not_the_same(self):
        wrong = audit.score_pair(self.row, output(), self.perfect)
        self.assertEqual((wrong['role_lost'], wrong['role_loss_same_predicate'], wrong['refused']), (1, 0, 1))
        self.row['gold']['events'] = []
        alarm = audit.score_pair(self.row, output((1, {})), output())
        self.assertEqual((alarm['negative'], alarm['negative_ok'], alarm['refused']), (1, 0, 0))
        self.assertEqual(alarm['turns_lost'], 1)
        self.assertEqual(alarm['nonempty_lost'], 0)

    def test_one_empty_turn_in_a_positive_dialogue(self):
        self.row['gold']['events'].pop(0)
        new = output((1, {'theme': self.name}))
        c = audit.score_pair(self.row, new, self.perfect)
        self.assertEqual((c['negative'], c['nonempty_turns'], c['turns_recovered']), (0, 1, 1))
        self.assertEqual((c['nonempty_recovered'], c['correct_nonempty_turns']), (0, 1))

    def test_reject_geometry_changes_and_mismatched_arguments(self):
        for change in ('raw', 'order', 'kind', 'duplicate', 'triples', 'engine'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                broken = deepcopy(self.perfect)
                if change == 'order':
                    broken['candidates'].reverse()
                elif change == 'kind':
                    broken['candidates'][0]['kind'] = 'state'
                elif change == 'duplicate':
                    broken['events'].append(broken['events'][0])
                elif change == 'raw':
                    broken['raw_sha256'] = 'mismatch'
                elif change == 'engine':
                    broken['engine_version'] = 'different'
                else:
                    broken['triples'] = []
                audit.score_pair(self.row, broken, self.perfect)

    def test_family_deltas_tie_and_duplicate_id_rejection(self):
        second = dict(self.row, id='two')
        current = {'one': self.perfect, 'two': output()}
        old = {'one': output(), 'two': self.perfect}
        report = audit.recount([self.row, second], current, old)
        self.assertEqual(report['family_net']['exact_turns'], {'tie': 1})
        self.assertEqual(report['metrics']['role_f1'], .666667)
        self.assertEqual(report['metrics']['turn_accuracy'], .5)
        for malformed in ([second, second], [second], []):
            with self.assertRaises(ValueError):
                audit.recount(malformed, current, old)

    def test_dev_only_and_score_drift(self):
        with patch.object(audit, 'controls', return_value=({'reference': None}, [])), \
                patch.object(audit, 'read_rows', side_effect=RuntimeError) as reader:
            with self.assertRaises(RuntimeError):
                audit.main()
            reader.assert_called_once_with('dev')
        report = audit.recount([self.row], {'one': self.perfect}, {'one': self.perfect})
        published = dict(report['metrics'], **report['counts'])
        published.update(domains={'daily': 1.}, by_role=report['by_role'], selection={'lost_tp': 0, 'removed_fp': 0},
                         role_misses=dict.fromkeys(audit.MISSES, 0), families=report['families'], omissions={})
        audit.compare(report, published)
        for change in (dict(role_hit=0), dict(domains={'daily': .3}), dict(role_misses={}), dict(by_role={}),
                       dict(quoted_f1=1.), dict(source_accuracy=1.), dict(families={}),
                       dict(omissions={'inactive_roles': 1}),
                       dict(selection={'lost_tp': 0, 'removed_fp': 0, 'new_tp': 1})):
            with self.assertRaises(ValueError):
                audit.compare(report, dict(published, **change))

    def test_omissions_use_final_events_and_distinguish_unavailable(self):
        a, b, c, d, e = ((0, i, i + 1) for i in range(5))
        offered = [dict(predicate=x, evidence=['fusion:alternative']) for x in (a, b)]
        offered.extend(dict(predicate=x) for x in (c, (0, 0, 2), (0, 1, 3), e))
        expected = {x: {'actor'} for x in (a, b, c, d, e)}
        # The active (0,0,2) disappears. Only (0,1,3) overlaps final omissions b and c.
        ledger = audit.predicate_changes(expected, {(0, 1, 3), e}, {(0, 0, 2)}, offered)
        self.assertEqual(ledger, dict(new_tp=1, replacement_fp=1, inactive_roles=1, inactive_predicates=1,
                                      overlap_roles=2, overlap_predicates=2,
                                      unavailable_roles=1, unavailable_predicates=1))

    def test_attribute_defaults_do_not_override_explicit_values(self):
        gold = [dict(predicate=[0, 0, 1], source='reported', status='possible'),
                dict(predicate=[0, 1, 2], source='reported', quoted=False, factuality=None)]
        result = [dict(gold[0], factuality='possible', status='asserted', quoted=True), dict(gold[1])]
        counts = audit.attributes(gold, result, self.row['turns'])
        self.assertEqual((counts['quoted_gold'], counts['quoted_hit'], counts['quoted_predicted']), (1, 1, 1))
        self.assertEqual((counts['factuality_gold'], counts['factuality_hit']), (1, 1))

    def test_bound_source_and_history_event_denominators(self):
        gold = self.row['gold']['events'][1]
        gold['roles']['actor'] = self.name
        gold['source_span'] = self.name
        event = self.perfect['events'][1]
        event['source_span'] = self.name

        def measure():
            predictions = {'one': self.perfect}
            return audit.recount([self.row], predictions, predictions)['metrics']

        initial = measure()
        self.assertEqual(initial['source_span_accuracy'], 1.)
        self.assertEqual(initial['historical_role_recall'], .5)
        self.assertEqual(initial['historical_role_hit_rate'], 1.)
        self.assertEqual(initial['historical_wrong_reference_rate'], 0.)
        self.assertEqual(initial['predicate_candidate_precision'], .666667)
        self.assertEqual(initial['mean_predicates_per_turn'], 1.5)
        self.assertEqual(initial['mean_arguments_per_turn'], .5)
        event['source_span'] = [1, 0, 1]
        self.assertEqual(measure()['source_span_accuracy'], 0.)
        event['source_span'] = [0, 0, 1]
        with self.assertRaises(ValueError):
            measure()

    def test_family_pairing_and_leave_one_out(self):
        second = dict(self.row, id='two', family='other')
        current = {'one': self.perfect, 'two': output()}
        old = {'one': output(), 'two': self.perfect}
        result = audit.recount([self.row, second], current, old)
        self.assertEqual(result['families'], dict(families=2, vs_state=dict(gain=1, loss=1, tied=0),
                                                  leave_one_out_delta_f1=[-1., 1.]))

    def test_risk_attributes_count_unmatched_anchors_and_use_factuality(self):
        self.row['gold']['events'][0].update(quoted=True, source='reported', factuality='asserted')
        self.row['gold']['events'][1].update(quoted=True, source='reported', factuality='possible')
        changed = output((0, {}), (2, {}))
        for item in changed['events']:
            item.update(quoted=True, source='reported', factuality='asserted', status='unknown', memory_eligible=True)
        report = audit.recount([self.row], {'one': changed}, {'one': self.perfect})
        self.assertEqual(report['metrics']['quoted_f1'], .5)
        self.assertEqual(report['metrics']['source_accuracy'], .5)
        self.assertEqual(report['metrics']['factuality_accuracy'], .5)
        self.assertEqual(report['counts']['memory_eligible_predicted'], 2)
        self.assertEqual(report['counts']['memory_eligible_hit'], 0)

    def test_history_miss_buckets_and_recovered_hit_outside_pool(self):
        without = output((1, {}))
        competing = deepcopy(without)
        competing['argument_candidates'] = self.perfect['argument_candidates']
        for reason, example in [('not_selected', output()), ('no_argument', without), ('wrong_choice', competing)]:
            c = audit.score_pair(self.row, example, self.perfect)
            self.assertEqual(c['role_' + reason], 1)
            self.assertEqual(c['historical_role_' + reason], 1)
        self.perfect['argument_candidates'] = []
        c = audit.score_pair(self.row, self.perfect, without)
        self.assertEqual(c['historical_role_hits_outside_pool'], 1)
        self.assertEqual(c['reachable'], 0)

    def test_validate_candidate_geometry_even_if_not_selected(self):
        item = self.perfect['argument_candidates'][0]
        for broken in (dict(item, span=[0, 0, 1]), dict(item, role='invalid'), item,
                       dict(item, predicate=[0, 2, 3], span=[1, 0, 1]),
                       dict(item, predicate=[1, 0, 2])):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                changed = deepcopy(self.perfect)
                changed['argument_candidates'].append(broken)
                audit.score_pair(self.row, changed, self.perfect)

    def test_save_preserves_previous_report_on_failure(self):
        with TemporaryDirectory() as folder:
            path = Path(folder, 'audit.json')
            audit.save({'ok': True}, path)
            with patch.object(Path, 'replace', side_effect=OSError), self.assertRaises(OSError):
                audit.save({'ok': False}, path)
            self.assertEqual(json.loads(path.read_text()), {'ok': True})
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_domain_and_per_role_counts_are_micro_averages(self):
        second = dict(self.row, id='two', domain='task')
        third = dict(self.row, id='three', domain='task')
        current = {'one': self.perfect, 'two': self.perfect, 'three': output()}
        report = audit.recount([self.row, second, third], current, current)
        self.assertEqual(report['domains'], {'daily': 1., 'task': .666667})
        self.assertEqual(report['by_role']['theme'], dict(gold=3, predicted=2, hit=2, f1=.8,
                                                         precision=1., recall=.666667))
        self.assertEqual(report['by_role']['result']['f1'], 0.)
