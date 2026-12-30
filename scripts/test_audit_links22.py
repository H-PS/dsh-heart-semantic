"""Synthetic malformed outputs and archived evidence checks for LINKS22."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from scripts import audit_links22 as audit

TURNS = [{'speaker': '甲', 'text': '😀猫'}, {'speaker': '乙', 'text': '跑了'}]
P, A = (1, 0, 1), (0, 2, 3)
GOLD = {(P, 'actor', A)}


def fixture(*, selected=True, offered=True, linked=False, eligible=False):
    result = audit.oracle.response()
    result['engine_version'] = result['provenance']['artifact'] = 's90-engine/1.4.0'
    upstream = dict(route='s90_lanes.joint')
    meta = dict(provenance=result['provenance'], upstream_provenance=upstream)
    arg = dict(role='actor', span=A, **meta)
    edge = dict(predicate=P, **arg)
    event = dict(predicate=P, arguments=[arg] if linked else [], memory_eligible=eligible,
                 status='unknown', factuality='asserted', **meta)
    result.update(events=[event] if selected else [], triples=[edge] if linked else [],
                  candidates=[dict(predicate=P, **meta)], argument_candidates=[edge] if offered else [])
    views = {name: dict(events=[]) for name in audit.VIEWS}
    if selected:
        view = dict(event)
        del view['upstream_provenance']
        view.update(provenance=upstream,
                    arguments=[dict(role='actor', span=A, provenance=upstream)] if linked else [])
        views['core']['events'] = [deepcopy(view)]
        views['attention']['events'] = [deepcopy(view)]
    return dict(result, consumer_views=views)


class ReplayTests(unittest.TestCase):
    def test_four_cells_hits_and_wrong_eligibility(self):
        outputs = [fixture(selected=s, offered=o, linked=s and o)
                   for s in (True, False) for o in (True, False)]
        positive = ('group', TURNS, {P}, GOLD)
        negative = ('group', TURNS, {P}, set())
        report = audit.breakdown([positive] * 4 + [negative], outputs + [fixture(linked=True, eligible=True)])
        cell = dict(missed_absent=1, missed_offered=1, selected_absent=1, selected_offered=1, gold=4, tp=1)
        self.assertEqual(report['gold_history'], dict(all=cell, gap_1=cell))
        counts = report['all_turn_tables_and_last_turn_errors']
        self.assertEqual((counts['wrong'], counts['memory_eligible_wrong'], counts['core_wrong'],
                          counts['attention_wrong'], counts['life_wrong']), (1, 1, 1, 1, 0))

    def test_future_and_split_surrogate_rejected(self):
        future = fixture()
        future['argument_candidates'][0].update(predicate=A, span=P)
        with self.assertRaisesRegex(AssertionError, 'future'):
            audit.tables(TURNS, future)
        split = fixture()
        split['argument_candidates'][0]['span'] = (0, 1, 3)
        with self.assertRaises(UnicodeDecodeError):
            audit.tables(TURNS, split)

    def test_cross_table_integrity(self):
        duplicate = fixture(linked=True)
        duplicate['triples'] *= 2
        missing = fixture(linked=True)
        missing['triples'] = []
        for result, reason in ((duplicate, 'duplicate'), (missing, 'disagreement'),
                               (fixture(linked=True, offered=False), 'disagreement'),
                               (fixture(eligible=1), 'eligibility type')):
            with self.subTest(reason=reason), self.assertRaisesRegex(AssertionError, reason):
                audit.tables(TURNS, result)

    def test_consumer_state_and_provenance_are_not_ignored(self):
        for field, value in (('memory_eligible', True), ('status', 'asserted'),
                             ('provenance', dict(route='other'))):
            output = fixture()
            output['consumer_views']['attention']['events'][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(AssertionError, 'content drift'):
                audit.tables(TURNS, output)
        with self.assertRaisesRegex(AssertionError, 'missing consumer'):
            output = fixture()
            output['consumer_views']['core']['events'] = []
            audit.tables(TURNS, output)

    def test_fingerprint_drift_blocks_inference(self):
        with patch.object(audit.inventory, 'fingerprint', return_value=dict(files_sha256='drift')), \
                patch.object(audit.decoder, 'decode_dialogue') as predict:
            with self.assertRaisesRegex(AssertionError, 'engine drift'):
                audit.audit()
            predict.assert_not_called()

    def test_archive_reconciles_without_engine_calls(self):
        report = json.loads((audit.oracle.REPORTS / 'LINKS22-audit.json').read_bytes())
        self.assertEqual(report['identity']['script_sha256'], audit.frozen.digest(audit.__file__))
        self.assertEqual(report['identity']['files_sha256'], audit.ENGINE)
        m = report['metrics']
        all_cells = report['diagnostics']['gold_history']
        totals = all_cells['all']
        for name, value in totals.items():
            self.assertEqual(value, sum(v[name] for k, v in all_cells.items() if k != 'all'))
        self.assertEqual(totals['tp'], m['history']['tp'])
        self.assertEqual(totals['gold'] - totals['tp'], sum(m['misses'].values()))
        self.assertEqual(totals['selected_offered'] + totals['missed_offered'], m['history_pool']['tp'])
        self.assertEqual(totals['selected_absent'], m['misses']['no_offered_link'])
        self.assertEqual(report['diagnostics']['all_turn_tables_and_last_turn_errors']['wrong'],
                         sum(m['errors'].values()))
