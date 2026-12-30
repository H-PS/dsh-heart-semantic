"""Only current, version-specific witnesses may support a terminal change."""
from unittest import TestCase
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.integration import peer_journal as journal
from s90_lanes.integration.tests.test_peer_journal import (
    FIRST, LAST, binding, message, review, stream,
)


class Observation(TestCase):
    def test_revoked_before_observation_never_decoded(self):
        rows = stream(binding(), FIRST, LAST)

        def now():
            if len(rows) == 3:
                rows.append(dict(binding(2, None), seq=4))
            return 10

        with patch.object(journal.api, 'analyze_dialogue', wraps=journal.api.analyze_dialogue) as decode:
            result = journal.review(rows, scope='room', clock=now)
            self.assertEqual((result['outcome'], result['cursor']), ('unavailable', 4))
            self.assertFalse(result['sources'] or result['changes'])
            decode.assert_not_called()

    def test_last_observation_rechecks_binding_message_and_reply(self):
        for mutation in ('revoke', 'deny', 'redirect'):
            with self.subTest(mutation=mutation):
                rows = stream(binding(), message('other', 'A', '嗯。'), FIRST,
                              dict(LAST, reply_to=['first', 1]))
                times = iter((10, 11))

                def now():
                    instant = next(times)
                    if instant == 11:
                        if mutation == 'revoke':
                            rows.append(dict(binding(2, None), seq=5))
                        elif mutation == 'deny':
                            rows[2]['allow_context'] = False
                        else:
                            rows[3]['reply_to'][0] = 'other'
                    return instant

                with self.assertRaisesRegex(ContractError, 'changed'):
                    journal.review(rows, scope='room', clock=now)


class ReplyWitness(TestCase):
    def setUp(self):
        self.parent = message('parent', 'A', '🧤我洗了床单。')
        self.reply = dict(LAST, reply_to=['parent', 1])

    def test_declared_parent_beats_intervening_speaker_match(self):
        rows = stream(binding(), self.parent, FIRST, self.reply)
        with patch.object(journal.api, 'analyze_dialogue', wraps=journal.api.analyze_dialogue) as decode:
            observed = journal.review(rows, scope='room')
            decode.assert_called_once()
            self.assertEqual([r['text'] for r in decode.call_args.args[0]],
                             [self.parent['text'], self.reply['text']])
        self.assertEqual([s['seq'] for s in observed['sources']], [2, 4])
        change, = observed['changes']
        self.assertEqual((change['predicate'], change['after']), ([1, 0, 1], [0, 2, 3]))
        self.assertEqual(observed, journal.review(rows + rows, scope='room'))
        third = dict(self.parent, text='她洗了床单。')
        self.assertFalse(review(binding(), third, FIRST, self.reply)['changes'])
        implicit = review(binding(), third, FIRST, LAST)
        self.assertEqual(implicit['changes'][0]['after'], [1, 0, 1])

    def test_nested_and_implicit_reply_path(self):
        question = message('q', 'A', '🪁四组的周报你看过吗？')
        answer = message('ans', 'B', '扫了一眼。', reply_to=['q', 1])
        request = message('ask', 'A', '请把五万改成八万。')
        for tail in ([request], [self.parent, dict(request, reply_to=['ans', 1])]):
            out = review(binding(), question, FIRST, answer, *tail)
            self.assertEqual([r['id'] for r in out['sources']], ['q', 'ans', 'ask'])
            actor, = out['changes']
            self.assertEqual(actor['after'], [0, 7, 8])
            self.assertEqual(actor['witnesses'], [[1, 0, 1], [0, 7, 8]])
        # The speaker explicitly selected their own earlier question, not
        # the intervening participant's answer.
        self.assertFalse(review(binding(), question, answer,
                                dict(request, reply_to=['q', 1]))['changes'])

    def test_skipped_control_blocks_descendants_but_not_fresh_dialogue(self):
        for word in ('撤回上一条。', '收回上一句。', '更正，我没洗。', '他说的。', '取消。'):
            with self.subTest(control=word):
                prefix = (binding(), self.parent, message('ctrl', 'A', word), self.reply)
                with patch.object(journal.api, 'analyze_dialogue') as decode:
                    for extra in ([], [dict(FIRST, reply_to=['last', 1])]):
                        result = review(*prefix, *extra)
                        self.assertEqual(result['outcome'], 'unavailable')
                        self.assertFalse(result['sources'] or result['changes'])
                    decode.assert_not_called()
                out = review(*prefix, FIRST, dict(LAST, id='new'))
                self.assertEqual([r['seq'] for r in out['sources']], [5, 6])

    def test_reply_branch_cannot_bypass_original_deadline_or_horizon(self):
        rows = stream(binding(), self.parent, dict(FIRST, expires_at=12), self.reply)
        out = journal.review(rows, scope='room', clock=iter((10, 12)).__next__)
        self.assertEqual(out['outcome'], 'stale')
        self.assertFalse(out['sources'] or out['changes'])
        middle = [message(str(i), 'B', '嗯。') for i in range(49)]
        for width in (20, 50):
            out = review(binding(), self.parent, *middle[:width-2], self.reply)
            self.assertEqual([r['seq'] for r in out['sources']], [2, width + 1])
        with patch.object(journal.api, 'analyze_dialogue') as decode:
            self.assertEqual(review(binding(), self.parent, *middle,
                                    self.reply)['outcome'], 'unavailable')
            decode.assert_not_called()

    def test_revision_and_hidden_parent_cannot_redirect(self):
        newer = dict(self.parent, version=2)
        with self.assertRaises(ContractError):
            review(binding(), self.parent, newer, FIRST, self.reply)
        out = review(binding(), self.parent, newer, FIRST, dict(self.reply, reply_to=['parent', 2]))
        self.assertEqual([(r['seq'], r['version']) for r in out['sources']], [(3, 2), (5, 1)])
        with patch.object(journal.api, 'analyze_dialogue') as decode:
            for block in (dict(FIRST, allow_context=False), dict(FIRST, expires_at=10),
                          dict(FIRST, world='fiction'), binding(2)):
                self.assertEqual(review(binding(), self.parent, block,
                                        self.reply)['outcome'], 'unavailable')
            decode.assert_not_called()
