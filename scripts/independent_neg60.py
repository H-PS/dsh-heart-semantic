"""Separate paired test for negative scope. Inference receives only raw turns."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import re
from time import process_time_ns
from unicodedata import normalize

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'reports/s90-final/v3/neg60-independent'
TREATMENT = 'contrastive_negation'
BASE = dict(mode='candidate', segment_consensus=True, state_subjects=True, subject_types=True,
            history_transfer='postposition')
ROUTES = {'base': (BASE, 's90-engine/1.14.0'),
          'trial': ({**BASE, TREATMENT: True}, 's90-engine/1.15.0')}
FLAGS = ('negated', 'quoted', 'hypothetical')
BACKGROUND = (
    '早市还开着吗？', '门口牌子写着十点收。', '我想去挑两个梨。', '别忘了伞。', '不是出太阳了吗？', '只是一小会儿。',
    '昨晚预报也这么讲。', '嗯，今天凉快点。', '上次那双雨靴还在吗？', '哪一双？', '就是后跟有星星的。', '没有了，脚趾顶得疼。',
    '哦，那就换双鞋。', '知道了。', '去不去听街头演出？', '不去了。', '我还挺想听的。', '今天好像没有演出。',
    '宣传栏贴了海报。', '你看看日期呢。', '啊，我看错了，是下个月。', '那时候再约。', '我得先问问我姐。', '要带她一起来吗？',
    '她说：“我没空。”', '那怎么还要问她？', '她家猫还得托我喂。', '哪只，是奶牛花的那只？', '是只白猫。', '叫什么呀？',
    '雪球。', '很形象嘛。', '冬天抱着睡可暖了。', '我对猫毛过敏。', '抱歉，忘了这茬。', '没关系。',
    '附近那家花店还养狗呢。', '门口趴着的那只？', '没错，天天晒得懒洋洋的。', '它看到别人会叫吗？', '从来没有。', '那还挺好。',
    '这会儿外面又下起来了。', '先歇会吧。', '正好我想看看书。', '耽误不了多久。', '先聊点别的。', '行。',
)


def require(ok, where):
    if not ok:
        raise ValueError(where)


def digest(item):
    return sha256(json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def surface(turns, p):
    require(isinstance(p, list) and len(p) == 3 and all(type(i) is int for i in p), 'bad index')
    i, a, b = p
    require(0 <= i < len(turns), 'bad turn')
    raw = turns[i]['text'].encode('utf-16-le')
    require(0 <= 2*a < 2*b <= len(raw), 'bad span')
    return raw[2*a:2*b].decode('utf-16-le')


def annotate(reply, n):
    text = ''
    marks, cues = [], []
    for token in re.split(r'(\*[^*]+\*|\[[^\]]+\])', reply):
        if token.startswith(('*', '[')):
            lo = len(text.encode('utf-16-le')) // 2
            (marks if token[0] == '*' else cues).append([n-1, lo, lo+len(token[1:-1].encode('utf-16-le'))//2])
            text += token[1:-1]
        else:
            text += token
    require(len(marks) == 1 and not re.search(r'[\[\]*]', text), 'annotation')
    return text, marks[0], cues


def cases():
    for i, (group, context, denied, affirmed) in enumerate(json.loads((DIR / 'pairs.json').read_bytes())):
        n = (2, 20, 50)[i % 3]
        for negative, reply in ((True, denied), (False, affirmed)):
            plain, p, cues = annotate(reply, n)
            turns = [dict(speaker='user' if t % 2 else 'peer', text=text) for t, text in enumerate(
                (*BACKGROUND[:n-2], context, plain))]
            require(len(turns) == n and bool(len(cues) % 2) == negative, 'bad group')
            yield dict(group=group, family=i, turns=turns, predicate=p, cues=cues,
                       flags=[negative, group == 'quote', group == 'condition'])


def manifest():
    def norm(text):
        return ''.join(c for c in normalize('NFKC', text).casefold() if c.isalnum())

    rows = list(cases())
    replies = {norm(r['turns'][-1]['text']) for r in rows}
    require(len(rows) == len(replies) == 72, 'duplicate replies')
    contexts = set()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        require(a['turns'][:-1] == b['turns'][:-1] and
                surface(a['turns'], a['predicate']) == surface(b['turns'], b['predicate']), 'paired target')
        contexts.add(norm(a['turns'][-2]['text']))
    require(len(contexts) == 36, 'repeated context')
    prior = set()
    refs = [ROOT / 's90_lanes/eval/data' / split / 'rows.jsonl' for split in ('train', 'dev')]
    for path in refs:
        for item in path.read_bytes().splitlines():
            prior.update(norm(t['text']) for t in json.loads(item)['turns'])
    require(not ((replies | contexts) & prior), 'reused text')
    files = [*refs, Path(__file__).resolve(), DIR/'pairs.json', DIR/'PROTOCOL.md', ROOT/'scripts/test_independent_neg60.py']
    return dict(files={str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in files},
                rows=digest(rows), prior_texts=len(prior), overlaps=0, routes=digest(ROUTES))


def tree():
    roots = ['s90_integrated', 's90_lanes/argument', 's90_lanes/joint', 's90_lanes/crossturn',
             's90_lanes/predicate', 's90_lanes/integration', 'baselines/s89_b']
    paths = [ROOT/'s90_lanes/competition.json', ROOT/'s90_lanes/__init__.py']
    for folder in roots:
        for file in (ROOT/folder).rglob('*'):
            rel = file.relative_to(ROOT/folder)
            if ('tests' not in rel.parts and not file.name.startswith('test_')
                    and file.suffix in ('.py', '.json') and file.is_file()):
                paths.append(file)
    return {str(f.relative_to(ROOT)): sha256(f.read_bytes()).hexdigest() for f in sorted(paths)}


def check_route(out, arm):
    diag = out['diagnostics']
    require(out['engine_version'] == ROUTES[arm][1] and diag['selected'] == diag['route_mode'] == 'candidate'
            and diag['stages'] == dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
            and not diag['input_mutations'] and not diag['errors'] and not diag['missing_modules']
            and all(diag[k]['status'] == 'RUN' for k in ('state_subjects', 'subject_types',
                                                         'history_transfer', 'segment_consensus'))
            and diag['history_transfer']['policy'] == 'postposition', 'degraded')
    require((diag[TREATMENT]['status'] == 'RUN' if arm == 'trial' else TREATMENT not in diag),
            'wrong switch')


def project(turns, out):
    from s90_integrated.schema import validate_result
    validate_result(out, turns)
    views = out['consumer_views']
    require(digest(views['core']['events']) == digest(out['events']), 'core changed')
    life = {digest(e) for e in views['life']['events']}
    events, writable = [], []
    for event in out['events']:
        if event['memory_eligible']:
            writable.append(digest(event))
        if event['predicate'][0] != len(turns) - 1:
            continue
        events.append(dict(predicate=event['predicate'], flags=[event[f] for f in FLAGS],
                           cues=event['attribution']['evidence']['negated'], source=event['source'],
                           factuality=event['factuality'], eligible=event['memory_eligible'],
                           life=digest(event) in life, frame=digest(event)))
    require(life <= set(writable), 'life outside eligible')
    return dict(proposals=[c['predicate'] for c in out['candidates'] if c['predicate'][0] == len(turns)-1],
                events=events, writable=writable, turns=digest(turns))


def score(row, obs):
    turns = row['turns']
    require(obs['turns'] == digest(turns), 'order drift')
    target = row['predicate']
    for span in obs['proposals']:
        require(span[0] == target[0] and surface(turns, span), 'candidate location')
    events = {}
    for e in obs['events']:
        p = tuple(e['predicate'])
        require(p not in events and e['predicate'] in obs['proposals'], 'wrong target')
        require(len(e['flags']) == 3 and all(type(x) is bool for x in [*e['flags'], e['eligible'], e['life']])
                and (not e['life'] or e['eligible']) and e['eligible'] == (e['frame'] in obs['writable']), 'flags')
        for span in e['cues']:
            require(surface(turns, span) and span[0] == p[0], 'cue location')
        events[p] = e
    e = events.get(tuple(target))
    gold, quoted, conditional = row['flags']
    risk = gold or quoted or conditional
    predicted = bool(e and e['flags'][0])
    polarity = bool(e and predicted == gold)
    exact_cue = bool(polarity and e['cues'] == row['cues'])
    exact = bool(exact_cue and e['flags'] == row['flags'] and e['source'] == ('reported' if quoted else 'speaker')
                 and e['factuality'] == ('not_asserted' if risk else 'asserted') and not (risk and e['eligible']))
    return Counter(rows=1, offered=int(target in obs['proposals']), selected=int(bool(e)), gold=int(gold),
                   predicted=int(predicted), tp=int(gold and predicted), fp=int(not gold and predicted),
                   polarity=int(polarity), exact_cue=int(exact_cue), exact=int(exact), risk=int(risk),
                   risk_asserted=int(bool(risk and e and e['factuality'] == 'asserted')),
                   risk_eligible=int(bool(risk and e and e['eligible'])), risk_life=int(bool(risk and e and e['life'])),
                   eligible=int(bool(e and e['eligible'])), writable=len(obs['writable']))


def summarize(rows, outputs, baseline):
    groups, families = defaultdict(Counter), defaultdict(list)
    for row, obs, before in zip(rows, outputs, baseline, strict=True):
        stats = score(row, obs)
        old = score(row, before)
        a, b = Counter(obs['writable']), Counter(before['writable'])
        stats.update(new_writable=(a-b).total(), lost_writable=(b-a).total(),
                     gains=int(stats['exact'] > old['exact']), losses=int(stats['exact'] < old['exact']))
        families[row['family']].append(stats)
        for key in ('all', row['group'], str(len(row['turns'])), 'denied' if row['flags'][0] else 'affirmed'):
            groups[key].update(stats)
    for pair in families.values():
        require(len(pair) == 2 and pair[0]['gold'] == 1 and pair[1]['gold'] == 0, 'invalid pair')
        groups['all'].update(pairs=1, pair_exact=int(all(s['exact'] for s in pair)),
                             pair_polarity=int(all(s['polarity'] for s in pair)))
    for s in groups.values():
        for name, x, n in (('precision', s['tp'], s['predicted']), ('recall', s['tp'], s['gold']),
                           ('f1', 2*s['tp'], s['predicted'] + s['gold'])):
            s[name] = round(x/n, 6) if n else None
    return dict(groups)


def cpu(times):
    require(all(type(n) is int and n > 0 for n in times), 'invalid CPU')
    return dict(ms=[round(sorted(times)[ceil(len(times)*q)-1]/1e6, 3) for q in (.5, .95, .99)],
                per_cpu_s=round(len(times)*1e9/sum(times), 3), first_ms=round(times[0]/1e6, 3))


def verify(data):
    rows = list(cases())
    pin = json.loads((DIR/'freeze.json').read_bytes())
    require(manifest() == pin and data['pin'] == digest(pin), 'evaluation freeze')
    require(data['tree'] == digest(json.loads((DIR/'model.json').read_bytes())), 'inference freeze')
    require(set(data['arms']) == set(ROUTES) and data['generated'] == 0 and data['calls'] == len(rows)*2,
            'arm coverage')
    base = data['arms']['base']['observations']
    for label, arm in data['arms'].items():
        obs = arm['observations']
        require(digest(obs) == arm['digest'] and len(arm['ns']) == len(rows) and cpu(arm['ns']) == arm['cpu'],
                'measurement drift')
        require(digest(summarize(rows, obs, base)) == digest(arm['metrics']), 'scoring drift')
    return {name: arm['metrics']['all'] for name, arm in data['arms'].items()}


def experiment():
    from resource import getrusage, RUSAGE_SELF
    pin, model = manifest(), tree()
    require(pin == json.loads((DIR/'freeze.json').read_bytes()) and
            model == json.loads((DIR/'model.json').read_bytes()), 'not frozen')
    from s90_lanes.integration.api import analyze_dialogue
    rows = list(cases())
    arms = {name: dict(observations=[], ns=[]) for name in ROUTES}
    for i, row in enumerate(rows):
        for name in list(ROUTES)[::1 if i % 4 in (0, 3) else -1]:
            turns = deepcopy(row['turns'])
            cfg = deepcopy(ROUTES[name][0])
            start = process_time_ns()
            out = analyze_dialogue(turns, cfg)
            ticks = process_time_ns() - start
            require(turns == row['turns'] and cfg == ROUTES[name][0], 'input change')
            check_route(out, name)
            arms[name]['observations'].append(project(turns, out))
            arms[name]['ns'].append(ticks)
    require(manifest() == pin and tree() == model, 'changed tree')
    for arm in arms.values():
        arm['digest'] = digest(arm['observations'])
        arm['metrics'] = summarize(rows, arm['observations'], arms['base']['observations'])
        arm['cpu'] = cpu(arm['ns'])
    report = dict(arms=arms, pin=digest(pin), tree=digest(model), generated=0, calls=len(rows)*len(arms),
                  peak_kib=getrusage(RUSAGE_SELF).ru_maxrss)
    verify(report)
    return report


def save(path, data):
    with (DIR/path).open('x', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=1)
        handle.write('\n')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['freeze', 'model', 'run', 'verify'])
    action = parser.parse_args().action
    if action == 'freeze':
        save('freeze.json', manifest())
    elif action == 'model':
        save('model.json', tree())
    elif action == 'run':
        require(not (DIR/'results.json').exists(), 'already tested')
        save('results.json', experiment())
    else:
        print(json.dumps(verify(json.loads((DIR/'results.json').read_bytes())), sort_keys=True))
