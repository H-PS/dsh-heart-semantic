"""Independent publication/restart pairs on original synthetic journals only."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

from s90_lanes.integration import focus, shadow

SCOPE, OWNER = 'demo:49', 'speaker'
CHANGES = ('expire', 'withdraw', 'replace')
CUES = {
    'named': '我已经取消了奶茶。',
    'relative': '我撤回上一句。',
    'replacement': '我说错了，奶茶是鲜花。',
    'denied': '我没有取消奶茶。',
    'quoted': '他说：“我取消奶茶。”',
    'conditional': '如果取消奶茶，我会说。',
    'unrelated': '我看了画册。',
    'peer': '我把奶茶取消了。',
}
RETIRE = {'named', 'relative', 'replacement'}


def require(test, why):
    if not test:
        raise ValueError(why)


def post(key, text, intent=False, **fields):
    return dict(id=key, speaker=OWNER, scope=SCOPE, version=1, text=text, allow_context=True,
                long_term_intent=intent) | fields


def ref(row):
    return {k: row[k] for k in ('id', 'version', 'scope', 'speaker')}


def label(row):
    return f"{row['id']}.{row['version']}"


def scenarios():
    """Publication prefix, updated journal and expectations, independent of engine output."""
    for kind in ('control', 'ambiguous', 'dependent'):
        cues = CUES if kind == 'control' else ('named',) if kind == 'ambiguous' else (
            'named', 'relative', 'unrelated')
        for cue in cues:
            for change in CHANGES + (() if kind == 'control' else ('evict',)):
                named = kind == 'ambiguous'
                old = post('old', '我订了奶茶。', True)
                rival = post('rival', '我带了奶茶。', True)
                edit = post('edit', CUES[cue], speaker='peer' if cue == 'peer' else OWNER)
                prefix = [old, edit]
                if named:
                    prefix.insert(int(change != 'evict'), rival)
                if kind == 'dependent':
                    prefix += [post('ack', '嗯。', reply_to=['edit', 1]),
                               post('reply', '我带了奶茶。', True, reply_to=['ack', 1])]
                prefix.append(post('observe', '好。'))
                removed = edit if kind == 'control' else rival if named else old
                if change == 'expire':
                    removed['expires_at'] = 2
                rows = prefix.copy()
                if change == 'withdraw':
                    rows.append(dict(ref(removed), version=2, withdrawn=True))
                if change == 'replace':
                    rows.append(post(removed['id'], '我看了漫画。', version=2, speaker=removed['speaker']))
                if change == 'evict':
                    rows.extend(post(f'gap{i}', '好。', allow_context=False)
                                for i in range(51 - len(rows) - 3))
                # The peer has the same first-person syntax and topic, but no shared identity.
                rows += [post('peer', '我收了奶茶。', True, speaker='peer'),
                         post('fresh', '我买了奶茶。', True), post('now', ' 🪭我喝了奶茶。\n')]
                key = f'{kind}/{cue}/{change}'
                target = 'reply.1' if kind == 'dependent' else 'old.1'
                keep = named or cue not in RETIRE
                yield key, prefix, rows, target, keep


def read(session, root, rows):
    value = session.snapshot(root)
    require(value and value['authorized'] and value['healthy'] and value['selected'] == 'candidate',
            'unhealthy focus')
    require(value['pas']['current'] == dict(text=rows[-1]['text'], speaker=OWNER), 'raw input drift')
    sources = value['sources']
    require(all(not source or source['speaker'] == OWNER for source in sources), 'peer leaked')
    material = value['pas']['context']
    require([m['turn'] for m in material] == [a['earlier'][0] for a in value['association']],
            'link and PAS differ')
    texts = {label(row): row['text'] for row in rows if not row.get('withdrawn')}
    require(all(texts[label(sources[m['turn']])] == m['text'] for m in material), 'wrong PAS version')
    require(sum(len(m['text'].encode('utf-16-le')) // 2 for m in material)
            == value['pas']['used_utf16'] <= value['pas']['budget_utf16'], 'budget drift')
    return dict(pco=sorted(label(sources[i]) for i in value['pco']['intent_turns']),
                pas=sorted(label(sources[m['turn']]) for m in material))


def branch(case, mode):
    key, prefix, rows, target, keep = case
    snapshot = deepcopy((prefix, rows))
    now = 1
    options = dict(scope=SCOPE, self_speaker=OWNER, mode='candidate', clock=lambda: now)
    session = focus.FocusSession(**options)
    previous = None
    if mode != 'cold':
        previous = session.begin(prefix)
        initial = read(session, previous, prefix)
        expected = {'old.1'}
        if key.startswith('ambiguous/'):
            expected.add('rival.1')
        elif key.split('/')[1] in RETIRE:
            expected.clear()
        if key.startswith('dependent/'):
            expected.add('reply.1')
        require(set(initial['pco']) == expected, f'{key} invalid precondition {initial}')
    now = 2
    size = 0
    if mode == 'restored':
        payload = session.checkpoint()
        require(type(payload) is bytes, 'checkpoint must be bytes')
        size = len(payload)
        session = focus.FocusSession(**options, checkpoint=payload,
                                     checkpoint_sha256=sha256(payload).hexdigest())
        require(session.begin(prefix) is None, 'published root reissued')
    root = session.begin(rows)
    if previous:
        require(session.snapshot(previous) is None and not session.merge(previous, []), 'stale handle')
    if session.claim_recall(root):
        session.merge(root, [ref(row) for row in rows if row.get('long_term_intent') and row['speaker'] == OWNER])
    require(not session.claim_recall(root), 'repeated recall')
    output = read(session, root, rows)
    require((prefix, rows) == snapshot, 'journal modified')
    require(set(output['pco'] + output['pas']) <= {target, 'fresh.1'}, f'{key}: unexpected version')
    return output, size


def measure(cases, mode):
    rows, durations, sizes = {}, [], []
    counts = Counter()
    cpu = process_time_ns()
    with patch.object(shadow, 'analyze_dialogue', wraps=shadow.analyze_dialogue) as calls:
        for case in cases:
            key, _, _, target, keep = case
            start = perf_counter_ns()
            out, size = branch(case, mode)
            durations.append(perf_counter_ns() - start)
            sizes.append(size)
            rows[key] = out
            group = key.split('/')[0] + ('_retain' if keep else '_exclude')
            counts[group] += 1
            for column in ('pco', 'pas'):
                counts[group + '_' + column + '_errors'] += (target in out[column]) != keep
                counts['lost_fresh_' + column] += 'fresh.1' not in out[column]
    cpu_ms = round((process_time_ns() - cpu) / 1e6, 3)
    require(calls.call_count == len(rows) * (1 if mode == 'cold' else 2), 'unexpected decodes')
    return dict(outcomes=rows, totals=counts, decoded=calls.call_count, max_checkpoint_bytes=max(sizes),
                cpu_ms=cpu_ms, wall_ms=[round(sorted(durations)[ceil(len(rows) * q) - 1] / 1e6, 3)
                                        for q in (.5, .95, .99)])


def run(restore=False):
    cases = list(scenarios())
    require(len(cases) == len({item[0] for item in cases}) == 40, 'bad scenario set')
    modes = ['cold', 'warm'] + (['restored'] if restore else [])
    files = [Path(focus.__file__)]
    if restore:
        files.append(files[0].with_name('focus_checkpoint.py'))
    origins = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    arms = {name: measure(cases, name) for name in modes}
    require(origins == {p.name: sha256(p.read_bytes()).hexdigest() for p in files}, 'code changed')
    return dict(synthetic=True, cases=len(cases), generated=0,
                case_sha256=sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                focus_sha256=origins['focus.py'], source_sha256=origins, arms=arms)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--restore', action='store_true')
    print(json.dumps(run(parser.parse_args().restore), indent=2, sort_keys=True))
