"""Host delivery, binding and evidence barriers for opt-in role review."""
from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import peer_journal as journal


def binding(version=1, members=('A', 'B')):
    return dict(scope='room', binding_version=version, members=members)


def message(key, speaker, text, **fields):
    return dict(dict(scope='room', id=key, speaker=speaker, text=text,
                     version=1, allow_context=True), **fields)


def stream(*rows):
    return [dict(row, seq=index) for index, row in enumerate(rows, 1)]


def review(*rows):
    return journal.review(stream(*rows), scope='room', clock=lambda: 10)


FIRST = message('first', 'A', '我洗了毛毯。')
LAST = message('last', 'B', '晒了吗？')
OTHER = message('other', 'C', '嗯。')


class PeerJournal(TestCase):
    def test_only_terminal_change_is_bound_to_original_utf16_and_versions(self):
        records = stream(binding(), message('prior', 'A', '嗯。'), binding(2),
                         message('question', 'A', '🪁四组的周报你看过吗？'),
                         message('answer', 'B', '扫了一眼。', reply_to=['question', 1]),
                         message('ask', 'A', '请把五万改成八万。'))
        original = deepcopy(records)
        result = journal.review(records, scope='room')
        self.assertEqual(records, original)
        self.assertEqual((result['cursor'], result['binding_version']), (6, 2))
        self.assertEqual([item['seq'] for item in result['sources']], [4, 5, 6])
        change, = result['changes']
        self.assertEqual(change['after'], [0, 7, 8])
        self.assertEqual(change['predicate'][0], 2)
        self.assertEqual(change['status'], 'unknown')
        self.assertTrue(change['unresolved'])
        self.assertFalse(change['memory_eligible'])
        self.assertNotIn('consumer_views', result)
        self.assertNotIn('周报', json.dumps(result, ensure_ascii=False))
        with self.assertRaises(TypeError):
            change['after'][0] = 1

    def test_outsider_or_conflict_stays_closed_until_strictly_newer(self):
        for close in (OTHER, binding(1, ('B', 'C')), binding(2, None)):
            with self.subTest(close=close), patch.object(journal.api, 'analyze_dialogue') as decode:
                result = review(binding(), close, binding(), FIRST, LAST)
                self.assertEqual(result['outcome'], 'unavailable')
                decode.assert_not_called()
            result = review(binding(), close, binding(3), FIRST, LAST)
            self.assertEqual(result['changes'][0]['reason'], 'addressee')
            self.assertEqual([item['seq'] for item in result['sources']], [4, 5])
        self.assertEqual(review(binding(), FIRST, LAST, binding(2, None))['sources'], [])

    def test_no_backdating_or_guess_from_two_visible_speakers(self):
        for records in ((FIRST, LAST), (FIRST, binding(), LAST),
                        (binding(), FIRST, binding(2), LAST),
                        (binding(), FIRST, binding(2, ('A', 'C')), LAST),
                        (binding(), FIRST, LAST, binding(2))):
            result = review(*records)
            self.assertEqual(result['changes'], [])
            self.assertFalse(result['sources'])
        for record in (binding(1, ('B', 'A')), FIRST, binding(2)):
            result = review(binding(2), FIRST, record, LAST)
            self.assertTrue(result['changes'])

    def test_replay_checks_typed_data_even_when_values_compare_equal(self):
        records = stream(binding(), FIRST, LAST)
        before = journal.review(records, scope='room')
        self.assertEqual(before, journal.review(records + records, scope='room'))
        for bad in (dict(records[0], binding_version=True), dict(records[0], seq=True),
                    dict(records[0], members=['A', 'C']), dict(records[1], version=True),
                    dict(records[1], text='另一份'), dict(records[2], allow_context=1),
                    dict(records[2], scope='other'), dict(records[2], seq=5)):
            with self.assertRaises(ContractError):
                journal.review(records + [bad], scope='room')
        for bad in (binding(0), binding(1, ('A', 'A')), binding(1, ('A', ' ')),
                    binding(1, 'AB'), dict(binding(), text='嗯。'), dict(FIRST, speaker='B')):
            with self.assertRaises(ContractError):
                review(binding(), FIRST, bad, LAST)

    def test_unavailable_body_and_preceding_turn_never_reach_decoder(self):
        for fields in (dict(allow_context=False), dict(world='fiction'), dict(world='unknown'),
                       dict(text='＞转述'), dict(expires_at=10)):
            hidden = message('gap', 'B', '不可用')
            hidden.update(fields)
            with self.subTest(fields=fields), patch.object(
                    journal.api, 'analyze_dialogue', wraps=journal.api.analyze_dialogue) as decode:
                self.assertFalse(review(binding(), FIRST, hidden, LAST)['changes'])
                decode.assert_called_once()
                self.assertEqual(decode.call_args.args[0], [dict(speaker='B', text=LAST['text'])])
                reply = dict(LAST, reply_to=['gap', 1])
                self.assertEqual(review(binding(), FIRST, hidden, reply)['outcome'], 'unavailable')
                decode.assert_called_once()

    def test_removal_and_reply_closure_do_not_compact_a_gap_into_evidence(self):
        reply = dict(LAST, reply_to=['first', 1])
        revoked = dict(scope='room', speaker='A', id='first', version=2, withdrawn=True)
        self.assertTrue(review(binding(), FIRST, reply)['changes'])
        self.assertFalse(review(binding(), FIRST, reply, revoked)['changes'])
        self.assertFalse(review(binding(), FIRST, binding(2), reply)['changes'])
        self.assertFalse(review(binding(), FIRST, binding(2), dict(FIRST, version=2), LAST)['changes'])
        revised = review(binding(), FIRST, dict(FIRST, version=2), LAST)
        self.assertEqual(revised['sources'][0]['version'], 2)
        self.assertEqual(revised['sources'][0]['seq'], 3)
        with self.assertRaises(ContractError):
            review(binding(), FIRST, dict(FIRST, version=2), reply)
        with self.assertRaises(ContractError):
            review(binding(), FIRST, revoked, dict(FIRST, version=3))

    def test_hidden_outsider_and_later_withdrawal_do_not_reactivate(self):
        revoked = dict(scope='room', speaker='C', id='other', version=2, withdrawn=True)
        result = review(binding(), dict(OTHER, allow_context=False), revoked, FIRST, LAST)
        self.assertEqual(result['outcome'], 'unavailable')
        self.assertFalse(result['sources'])

    def test_recheck_after_inference_rejects_expiry_mutation_and_downgrade(self):
        records = stream(binding(), dict(FIRST, expires_at=11), LAST)
        for end in (11, 9):
            result = journal.review(records, scope='room', clock=iter([10, end]).__next__)
            self.assertEqual(result['outcome'], 'stale')
            self.assertFalse(result['changes'] or result['sources'])
        with patch.object(journal.api, 'analyze_dialogue', return_value={'diagnostics': {}}):
            result = journal.review(records, scope='room', clock=lambda: 10)
            self.assertEqual(result['outcome'], 'degraded')
            self.assertFalse(result['changes'] or result['sources'])
        original = journal.api.analyze_dialogue

        def intervene(*args):
            records.append(dict(binding(2, None), seq=4))
            return original(*args)

        with patch.object(journal.api, 'analyze_dialogue', side_effect=intervene):
            with self.assertRaisesRegex(ContractError, 'changed'):
                journal.review(records, scope='room', clock=lambda: 10)

    def test_budget_includes_old_participants_and_rejects_truncation(self):
        history = [message(str(index), 'A', '嗯。') for index in range(254)]
        self.assertTrue(review(binding(), *history[:48], FIRST, LAST)['changes'])
        with patch.object(journal.api, 'analyze_dialogue') as decode:
            result = review(binding(), *history[:49], FIRST, LAST)
            self.assertEqual(result['outcome'], 'unavailable')
            self.assertFalse(review(binding(), OTHER, *history[:250], FIRST, LAST)['changes'])
            with self.assertRaises(ContractError):
                review(binding(), *history, FIRST, LAST)
            decode.assert_not_called()
        self.assertTrue(review(binding(), OTHER, *history[:251], binding(2), FIRST, LAST)['changes'])
