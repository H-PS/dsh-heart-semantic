"""Check the synthetic transport protocol and replay just the pinned semantic code."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from unittest import TestCase

from scripts import audit_transport29 as audit


def read(name):
    return json.loads((audit.OUT / name).read_bytes())


def check_roster(snapshot, case, *, focus=False):
    """Check live host coordinates even when two versions contain identical text."""
    key = case['name']
    live = case['rows']
    if key == 'withdrawn':
        live = [live[0], live[-1]]
    elif key == 'rebound':
        live = [live[2], *live[-2:]]
    expected = []
    for row in live:
        if focus and not (row['id'] == 'now' or row['id'] == 'old' and case['expect']):
            expected.append(None)
        else:
            expected.append({k:row[k] for k in ('id','version','speaker')})
    audit.require(snapshot['sources'] == expected, 'wrong roster or redaction')
    audit.require(snapshot['pco']['current_turn'] == len(live)-1, 'wrong focus turn')
    visible = {i for i, r in enumerate(live)
               if r['id'] == 'now' or r['id'] == 'old' and case['expect']}
    if not focus:
        att = snapshot['consumer_views']['attention']
        for frame in [*att['events'], *att['candidates'], *att['argument_candidates']]:
            spans = [frame['predicate'], *(a['span'] for a in frame.get('arguments', []))]
            if 'span' in frame:
                spans.append(frame['span'])
            for t, x, y in spans:
                audit.require(t in visible and 0 <= x < y, 'unauthorized coordinate')
                raw = live[t]['text'].encode('utf-16-le')
                audit.require(y*2 <= len(raw) and raw[2*x:2*y].decode('utf-16-le'), 'invalid span')


class TransportTests(TestCase):
    def test_predeclared_cases_archive_and_order(self):
        cases = list(audit.cases())
        self.assertEqual(len({c['name'] for c in cases}), 27)
        frozen = read('TRANSPORT29-freeze.json')
        self.assertEqual(frozen['protocol'], audit.protocol())
        before = read('TRANSPORT29-before.json')
        self.assertEqual(before['protocol'], frozen['protocol'])
        self.assertEqual(before['changed'], {})
        for case, row in zip(cases, before['rows'], strict=True):
            self.assertEqual((case['name'], case.get('kind', 'natural'), case['expect']),
                             (row['name'], row['kind'], row['expected']))
            for path in ('focus', 'shadow'):
                self.assertIsInstance(row[path]['errors'], list)

    def test_live_projection_preserves_valid_events_and_rejects_damaged_traces(self):
        after = read('TRANSPORT29-after.json')
        self.assertEqual(after['protocol'], audit.protocol())
        records = read('TRANSPORT29-replay.json')
        for label, commit in [('before', read('TRANSPORT29-freeze.json')['baseline']),
                              ('after', 'df7bd51cf2541e1508012d77f55dffb600059f4b')]:
            data = (audit.OUT / f'TRANSPORT29-{label}.json').read_bytes()
            self.assertEqual(records[label]['commit'], commit)
            self.assertEqual(records[label]['sha256'], sha256(data).hexdigest())

        for case, expected in zip(audit.cases(), after['rows'], strict=True):
            with self.subTest(name=case['name']):
                row = audit.observe(case)
                for route in ('shadow', 'focus'):
                    result = row[route]
                    self.assertEqual(result['errors'], [], route)
                    if route == 'focus' and case['name'] == 'expired-reply':
                        self.assertIs(result['no_root'], True)
                        continue
                    self.assertIs(result['healthy'], case.get('kind') != 'damaged', route)
                    self.assertEqual(result['materials'], len(case['expect']), route)
                self.assertEqual(row['shadow']['assertions'], int(case.get('kind') in ('valid', 'opaque')))
                self.assertEqual(row, expected)

    def test_same_surface_new_revision_and_hidden_coordinates(self):
        from s90_lanes.integration import focus, shadow
        for case in audit.cases():
            if 'kind' in case:
                continue
            with self.subTest(name=case['name']):
                rows = case['rows']
                snap = shadow.build_shadow(rows, **audit.OPTIONS)
                audit.inspect(snap, case)
                audit.check_views(snap, case)
                check_roster(snap, case)
                session = focus.FocusSession(clock=lambda:30., **audit.OPTIONS)
                root = session.begin(rows)
                if case['name'] == 'expired-reply':
                    self.assertIsNone(root)
                    continue
                view = session.snapshot(root)
                check_roster(view, case, focus=True)
                if case['name'] == 'rebound':
                    bad = json.loads(json.dumps(view))
                    bad['sources'][0]['version'] = 1
                    with self.assertRaisesRegex(ValueError, 'roster'):
                        check_roster(bad, case, focus=True)
                if case['name'] == 'clean':
                    bad = json.loads(json.dumps(snap))
                    bad['consumer_views']['attention']['candidates'].append(dict(predicate=[0, 0, 1]))
                    with self.assertRaisesRegex(ValueError, 'unauthorized'):
                        check_roster(bad, case)

    def test_surface_and_coordinate_mutations_are_detected(self):
        case = next(c for c in audit.cases() if c['name']=='clean')
        source = dict(id='old', speaker=audit.SPEAKER, version=1)
        snap = dict(sources=[None, source, None, dict(source, id='now')], authorized=True,
                    association=[dict(earlier=[1,5,7], now=[3,5,7])],
                    pas=dict(current=dict(speaker=audit.SPEAKER, text=case['rows'][-1]['text']),
                             context=[dict(turn=1, text=case['rows'][1]['text'])], used_utf16=8))
        self.assertEqual(audit.inspect(snap, case), ['old'])
        for name in ('current', 'source', 'speaker', 'link', 'cost', 'turn'):
            bad = deepcopy(snap)
            if name == 'current':
                bad['pas']['current']['text'] += '。'
            elif name == 'source':
                bad['pas']['context'][0]['text'] = case['rows'][2]['text']
            elif name == 'speaker':
                bad['sources'][1]['speaker'] = 'peer'
            elif name == 'link':
                bad['association'][0]['earlier'][1] -= 1
            elif name == 'cost':
                bad['pas']['used_utf16'] -= 1
            else:
                bad['association'][0]['now'][0] -= 1
            with self.subTest(name=name), self.assertRaises(ValueError):
                audit.inspect(bad, case)


def replay(commit, archive):
    """No checkout. Use a checked semantic file list and omit evaluation datasets."""
    import os
    import re
    import shutil
    import subprocess
    import sys
    from tempfile import TemporaryDirectory

    audit.require(re.fullmatch('[0-9a-f]{40}', commit), 'full commit required')
    audit.require(archive in ('before', 'after'), 'choose before or after')
    expected = read(f'TRANSPORT29-{archive}.json')
    freeze = read('TRANSPORT29-freeze.json')
    if archive == 'before':
        audit.require(commit == freeze['baseline'], 'wrong base')
    manifest = audit.OUT / 'MATERIALS26-before-pin.json'
    audit.require(sha256(manifest.read_bytes()).hexdigest() ==
                  '1329ad79ed44c46c1b312cffab145538e481782986eabc51816ce7ef62437321',
                  'unexpected file list')
    files = read(manifest.name)
    audit.require(expected['changed'].keys() <= freeze['pin'].keys() <= files.keys(), 'unknown file')
    files.update(freeze['pin'])
    files.update(expected['changed'])
    batch = ''.join(f'{commit}:{file}\n' for file in files).encode()
    blobs = subprocess.check_output(['git','cat-file','--batch'], input=batch, cwd=audit.ROOT)
    with TemporaryDirectory(prefix='s90-transport29-') as temp:
        tree = Path(temp)
        for file, checksum in files.items():
            header, _, body = blobs.partition(b'\n')
            parts = header.split()
            audit.require(len(parts) == 3 and parts[1] == b'blob', 'missing dependency')
            size = int(parts[2])
            data, blobs = body[:size], body[size+1:]
            audit.require(sha256(data).hexdigest()==checksum, 'changed dependency')
            target = tree / file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        audit.require(not blobs, 'unexpected response')
        for path in (Path(audit.__file__).resolve(), audit.OUT / 'TRANSPORT29-freeze.json'):
            target = tree / path.relative_to(audit.ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        result = subprocess.check_output([sys.executable, '-B', '-m', 'scripts.audit_transport29'],
            cwd=tree, env=dict(os.environ, PYTHONPATH='', PYTHONHASHSEED='0', OMP_NUM_THREADS='1'))
        audit.require(json.loads(result) == expected, 'observations differ')
    return dict(commit=commit, archive=archive, files=len(files), cases=len(expected['rows']),
                sha256=sha256(result).hexdigest())


if __name__ == '__main__':
    import sys
    print(json.dumps(replay(*sys.argv[1:]), sort_keys=True))
