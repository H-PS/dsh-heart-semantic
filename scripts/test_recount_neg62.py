"""Use toy controls for verifier failure paths and the retired archive for replay."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts import recount_neg62 as audit


def example():
    text, predicate, cues = audit.parse('🚲[没]*动*过', 1)
    turns = [dict(speaker='peer', text='动过吗？'), dict(speaker='user', text=text)]
    row = dict(turns=turns, predicate=predicate, flags=[True, False, False], cues=cues)
    frame = 'f'*64
    event = dict(predicate=predicate, flags=list(row['flags']), cues=deepcopy(cues), eligible=False, life=False,
                 source='speaker', factuality='not_asserted', frame=frame)
    return row, dict(turns=audit.digest(turns), proposals=[predicate], writable=[], events=[event])


class RecountTests(TestCase):
    def test_cues_and_utf16(self):
        row, obs = example()
        self.assertEqual(row['predicate'], [1, 3, 4])
        self.assertEqual(row['cues'], [[1, 2, 3]])
        self.assertTrue(audit.inspect(row, obs)['exact'])
        obs['events'][0]['cues'] = [[1, 0, 2]]
        self.assertFalse(audit.inspect(row, obs)['exact'])
        for cue in ([0, 1, 2], [1, 1, 3], [1, 2, 8], [True, 2, 4]):
            obs['events'][0]['cues'] = [cue]
            with self.assertRaises(ValueError):
                audit.inspect(row, obs)

    def test_parse_failures(self):
        for invalid in ('*忘*了*吗*', '[不*是*]', '[]*缺*', '*断', '没做'):
            with self.assertRaises(ValueError):
                audit.parse(invalid, 0)

    def test_unsafe_frame_or_absent_target(self):
        row, obs = example()
        event = obs['events'][0]
        event.update(eligible=True, life=True, factuality='asserted')
        with self.assertRaises(ValueError):
            audit.inspect(row, obs)
        obs['writable'] = [event['frame']]
        counts = audit.inspect(row, obs)
        self.assertTrue(counts['risk_eligible'] and counts['risk_asserted'] and counts['risk_life'])
        self.assertFalse(counts['exact'])
        obs['events'].clear()
        counts = audit.inspect(row, obs)
        self.assertTrue(counts['offered'] and counts['gold'])
        self.assertFalse(counts['selected'] or counts['polarity'] or counts['exact'])

    def test_timings(self):
        self.assertEqual(audit.timings([n*10**6 for n in range(72, 0, -1)])['ms'], [36, 69, 72])
        for wrong in ([1]*71, [1]*71+[0], [True]*72):
            with self.assertRaises(ValueError):
                audit.timings(wrong)

    def test_event_and_selection_consistency(self):
        for error in ('missing', 'repeat', 'duplicate', 'not_boolean', 'life', 'malformed', 'reused'):
            with self.subTest(error=error):
                row, obs = example()
                e = obs['events'][0]
                if error == 'missing':
                    obs['proposals'].clear()
                elif error == 'repeat':
                    obs['proposals'].append(e['predicate'])
                elif error == 'duplicate':
                    obs['events'].append(deepcopy(e))
                elif error == 'not_boolean':
                    e['flags'][0] = 1
                elif error == 'life':
                    e['life'] = True
                elif error == 'malformed':
                    e['frame'] = 'g'*64
                elif error == 'reused':
                    obs['proposals'].append([1, 0, 2])
                    obs['events'].append(dict(e, predicate=[1, 0, 2]))
                with self.assertRaises(ValueError):
                    audit.inspect(row, obs)

    def test_strict_scoring_keeps_source_and_factuality(self):
        row, obs = example()
        e = obs['events'][0]
        e['source'] = 'reported'
        self.assertFalse(audit.inspect(row, obs)['exact'])
        row['flags'][1] = True
        self.assertFalse(audit.inspect(row, obs)['exact'])
        e['flags'][1] = True
        self.assertTrue(audit.inspect(row, obs)['exact'])
        e['factuality'] = 'possible'
        self.assertFalse(audit.inspect(row, obs)['exact'])

    def test_pair_multisets_unlabeled_events_and_missing_prediction(self):
        row, obs = example()
        row.update(family=0, group='focus')
        turns = [row['turns'][0], dict(speaker='user', text='🚲已动过')]
        other = dict(row, turns=turns, flags=[False]*3, cues=[])
        # A missing affirmative prediction cannot complete the pair.
        missing = dict(obs, turns=audit.digest(turns), events=[])
        frame = 'a'*64
        extra = dict(obs['events'][0], predicate=[1, 0, 2], frame=frame, eligible=True)
        before = dict(obs, writable=[frame, 'b'*64, 'b'*64], events=obs['events']+[extra],
                      proposals=obs['proposals']+[[1, 0, 2]])
        after = dict(obs, writable=['b'*64, 'c'*64])
        data, new, old = [row, other], [after, missing], [before, missing]
        stats = audit.metrics(data, new, old)
        self.assertEqual(stats['all']['lost_writable'], 2)
        self.assertEqual(stats['all']['new_writable'], 1)
        self.assertEqual(stats['all']['pair_polarity'], 0)
        self.assertIsNone(stats['affirmed']['f1'])
        changes = audit.compare(data, old, new)
        self.assertEqual(changes['last_turn']['unlabeled_eligibility_lost'], 1)
        self.assertEqual(changes['last_turn']['target_eligibility_lost'], 0)
        self.assertEqual(changes['prior_turns'], dict(lost_writable=1, new_writable=1))
        self.assertEqual(changes['pairs']['both_failed'], 1)
        with self.assertRaisesRegex(ValueError, 'pair order'):
            audit.metrics([row, row], [after]*2, [before]*2)

    def test_untrusted_freeze_rejected_before_resolving_paths(self):
        with TemporaryDirectory() as folder, patch.object(audit, 'DIR', Path(folder)):
            (audit.DIR/'freeze.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'freeze.json'):
                audit.verify()

    def test_archive_and_recount_drift(self):
        results = audit.verify()
        self.assertEqual(results['base']['cells'], 279)
        self.assertEqual(results['trial']['cells'], 279)
        self.assertEqual(results['posthoc']['pairs']['gained'], 20)
        self.assertEqual(results['posthoc']['pairs']['lost'], 0)
        self.assertEqual(results['posthoc']['prior_turns'], dict(lost_writable=0, new_writable=0))
        data = audit.rows(json.loads((audit.DIR/'pairs.json').read_bytes()),
                          (audit.ROOT/'scripts/independent_neg60.py').read_bytes())
        stored = json.loads((audit.DIR/'results.json').read_bytes())
        for field in ('coverage', 'CPU', 'metrics', 'records', 'dialogue order'):
            with self.subTest(field=field):
                report = deepcopy(stored)
                trial = report['arms']['trial']
                if field == 'coverage':
                    report['generated'] = False
                elif field == 'CPU':
                    trial['ns'][0] += 1000000
                elif field == 'metrics':
                    trial['metrics']['50']['risk_life'] += 1
                else:
                    trial['observations'].reverse()
                    if field == 'dialogue order':
                        trial['digest'] = audit.digest(trial['observations'])
                with self.assertRaisesRegex(ValueError, field):
                    audit.recount(data, report)
