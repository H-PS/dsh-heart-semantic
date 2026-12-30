"""Reproducibility checks on public, synthetic delivery records only."""
from copy import deepcopy
import json
from unittest import TestCase

from scripts import audit_modal68 as audit


class DeliveryAudit(TestCase):
    def test_replay_matches_all_original_observations(self):
        replay = json.loads((audit.DIR / 'MODAL68-replay.json').read_bytes())
        self.assertEqual(replay['runs'], audit.archived()['runs'])
        self.assertEqual(replay['post_cue'], audit.audit(replay['runs']))
        self.assertEqual(replay['summary'], audit.summarize(replay['runs']))
        self.assertEqual(len(replay['runs']), 42)
        self.assertEqual(replay['post_cue']['journal']['risk']['n'], 52)
        self.assertEqual(replay['post_cue']['journal']['direct']['n'], 34)
        for t in audit.trials():
            if t.group == 'redelivery':
                self.assertEqual(list(audit.schedule(t)), [3, 6])

    def test_cannot_drop_or_duplicate_a_step_or_mix_claims(self):
        for change in ('case', 'arm', 'index', 'cold', 'core'):
            data = audit.archived()['runs']
            obs = data['plain']['local']
            if change == 'case':
                del data['plain']
            elif change == 'arm':
                del data['plain']['journal']
            elif change == 'index':
                obs['steps'].append(obs['steps'][-1])
            elif change == 'cold':
                obs['cold'] = None
            else:
                obs['steps'][0]['core'] = 'changed'
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.summarize(data)

    def test_source_geometry_and_visible_budget(self):
        trial = next(t for t in audit.trials() if t.name == 'plain')
        raw = audit.views56.build_journal(trial.rows, compare=True, modal_policy='journal', **audit.a.SCOPE)
        self.assertTrue(audit.inspect(trial, trial.rows, raw, 'journal')['links'])
        for change in ('offset', 'origin', 'current', 'arm', 'usage', 'source', 'version'):
            out = json.loads(json.dumps(raw))
            edge = out['report_links'][0]
            if change == 'offset':
                edge['content'][2] -= 1
            elif change == 'origin':
                edge['origin'][0] = False
            elif change == 'current':
                out['pas']['current']['text'] += ' '
            elif change == 'arm':
                out['arms']['bounded']['sources'].append(deepcopy(out['sources'][0]))
            elif change == 'usage':
                out['pas']['used_utf16'] += 1
            elif change == 'source':
                out['sources'][0]['version'] += 1
            else:
                out['consumer_version'] = 'report-continuity/7'
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.inspect(trial, trial.rows, out, 'journal')
