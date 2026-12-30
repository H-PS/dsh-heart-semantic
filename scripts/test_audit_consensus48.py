"""Synthetic checks for the installed consensus audit. No evaluation files needed."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from scripts import audit_consensus48 as check

ADD, DROP = [check.POLICY + ':' + op for op in ('add', 'drop')]
ALT = check.audit.ALT


def item(pos, *evidence):
    return dict(predicate=[0, pos, pos+1], kind='explicit', evidence=['base', *evidence])


def output(enabled, candidates):
    diag = dict(route_mode='candidate', selected='candidate', stages=check.STAGES,
                input_mutations=[], errors={}, missing_modules=[], segment_decoder='rank:segment-empty',
                role_decoder='rank:role-v3', state_subjects=dict(status='RUN'), subject_types=dict(status='RUN'))
    if enabled:
        diag['segment_consensus'] = dict(status='RUN', policy=check.POLICY, target_sha256=check.TARGET,
                                         auxiliary_sha256=check.AUX, promoted=1, demoted=1)
    return dict(diagnostics=diag, candidates=candidates, engine_version=check.VERSIONS[enabled])


class Binding(TestCase):
    def test_public_counts_must_match_observed_changes(self):
        old = [item(0, ALT), item(1), item(2)]
        new = [item(0, ADD), item(1, ALT, DROP), item(2)]
        self.assertEqual(check.checked_votes(output(True, new), True), check.compare_votes(old, new))
        self.assertEqual(check.checked_votes(output(False, old), False), dict(promoted=0, demoted=0))
        for recorded in (True, 1.0, 0):
            result = output(True, new)
            result['diagnostics']['segment_consensus']['promoted'] = recorded
            with self.subTest(recorded=recorded), self.assertRaisesRegex(ValueError, 'unverified'):
                check.checked_votes(result, True)

    def test_fail_closed_on_wrong_engine_hidden_fallback_or_artifact(self):
        result = output(True, [item(0, ADD), item(1, ALT, DROP)])
        for context, field, replacement in [
                ((), 'engine_version', check.VERSIONS[0]),
                (('diagnostics',), 'errors', {'predicate': 'failed'}),
                (('diagnostics',), 'stages', dict(check.STAGES, s90_integrated='RUN')),
                (('diagnostics',), 'subject_types', dict(status='NOT_RUN')),
                (('diagnostics', 'segment_consensus'), 'status', 'NOT_RUN'),
                (('diagnostics', 'segment_consensus'), 'auxiliary_sha256', check.TARGET),
                (('diagnostics', 'segment_consensus'), 'target_sha256', check.AUX)]:
            modified = deepcopy(result)
            node = modified
            for key in context:
                node = node[key]
            node[field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                check.checked_votes(modified, True)

    def test_markers_cannot_be_forged_on_an_unchanged_member(self):
        with self.assertRaisesRegex(ValueError, 'marker transition'):
            check.compare_votes([item(1)], [item(1, ADD)])
        for revised in (item(0, ALT, ADD), item(0, DROP), item(0, ADD, ADD),
                        item(0, ALT, ALT, DROP), item(0, ADD, DROP)):
            with self.subTest(revised=revised), self.assertRaisesRegex(ValueError, 'markers'):
                check.checked_votes(output(True, [revised]), True)
        with self.assertRaisesRegex(ValueError, 'markers'):
            check.checked_votes(output(False, [item(1, ADD)]), False)

    def test_geometry_width_and_overlap(self):
        with self.assertRaisesRegex(ValueError, 'geometry'):
            check.compare_votes([item(1)], [item(2)])
        pair = [dict(item(0), predicate=[0, 0, 2]), item(1)]
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            check.compare_votes(pair, pair)
        wide = [item(i) for i in range(9)]
        check.compare_votes(wide[:8], wide[:8])
        with self.assertRaisesRegex(ValueError, 'budget'):
            check.compare_votes(wide, wide)
        total = [dict(item(0), predicate=[i // 8, i % 8, i % 8 + 1]) for i in range(193)]
        check.compare_votes(total[:192], total[:192])
        with self.assertRaisesRegex(ValueError, 'budget'):
            check.compare_votes(total, total)


class Reproduction(TestCase):
    def test_changed_reference_rejected_before_data(self):
        with patch.object(check, 'REFERENCE') as old, patch.object(check, 'read_rows') as read:
            old.read_bytes.return_value = b'{}'
            with self.assertRaisesRegex(ValueError, 'changed reference'):
                check.main()
            read.assert_not_called()

    def test_source_signature_checked_even_when_all_counts_agree(self):
        prior = output(False, [])
        prior.update(events=[], triples=[], argument_candidates=[])
        turns = check.trajectory(1)
        rows = [dict(id='a', domain='daily', family='A', turns=turns, gold=dict(events=[]))]
        base = {'a': prior}
        snapshot = check.scorer.recount(rows, base, base)
        snapshot.update(check.audit.breakdown(rows, base, base))
        snapshot.update(signature=check.audit.signature(base.values()), operations={})
        self.assertEqual(check.stored_summary(rows, base, base, snapshot)['signature'], snapshot['signature'])
        with self.assertRaisesRegex(ValueError, 'signature'):
            check.stored_summary(rows, base, base, dict(snapshot, signature='changed'))
        self.assertEqual(prior['engine_version'], check.VERSIONS[0])

    def test_rollback_rejects_consumer_drift_even_with_matching_events(self):
        prior = dict(output(False, []), consumer_views={'core': []})
        revised = output(True, [])
        rollback = dict(prior, consumer_views={'core': [{}]})
        answers = [(result, {}, (0, 0)) for result in (prior, revised, prior, revised, rollback)]
        with patch.object(check, 'decode', side_effect=answers):
            with self.assertRaisesRegex(ValueError, 'switch-off'):
                check.dev([dict(id='a', turns=[])], {})

    def test_stress_anchors_use_surrogate_pairs_and_do_not_reward_omissions(self):
        with patch.object(check, 'PROBES', ((0, '送', 'hypothetical'),)):
            turns = [dict(text='🍵送茶')]
            candidate = {'predicate': [0, 2, 3]}
            [record] = check.probe(turns, dict(candidates=[candidate], events=[]))
            self.assertTrue(record['offered'])
            self.assertFalse(record['selected'])
            self.assertFalse(record['recognized'])
            self.assertIsNone(record['eligible'])
        self.assertEqual(len(check.trajectory(50)), 50)
        self.assertEqual(check.trajectory(50)[:20], check.trajectory(20))

    def test_nearest_rank_and_throughput(self):
        values = [(i * 10**6, i * 2 * 10**6) for i in range(21, 0, -1)]
        measured = check.distribution(values)
        self.assertEqual(measured['cpu_ms'], dict(p50=11, p95=20, p99=21))
        self.assertEqual(measured['wall_ms'], dict(p50=22, p95=40, p99=42))
        self.assertEqual(measured['calls_per_wall_second'], 45.455)
