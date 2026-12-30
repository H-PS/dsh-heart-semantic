"""Frozen synthetic probes of public engine routes. Only the float control uses train."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/s90-final/v3'
PIN = OUT / 'RECHECK36-freeze.json'
ROUTES = ('s90-engine', 's90-engine-guard')
ALT = 'fusion:alternative'


def span(turns, index, piece):
    text = turns[index]['text']
    if not piece or text.count(piece) != 1:
        raise ValueError('ambiguous or missing anchor')
    left = text.index(piece)
    return [index, len(text[:left].encode('utf-16-le')) // 2,
            len(text[:left+len(piece)].encode('utf-16-le')) // 2]


def case(name, speakers, text, anchors=(), forbid=(), no_events=False):
    turns = [dict(speaker={'我': 'user', '甲': 'guest', '乙': 'peer'}[s], text=t)
             for s, t in zip(speakers, text.split('|'), strict=True)]
    targets = []
    for index, pred, roles, flag in anchors:
        targets.append(dict(predicate=span(turns, index, pred), flag=flag,
                            roles={role: span(turns, t, piece) for role, t, piece in roles}))
    if any(turns[i]['speaker'] != 'user' for i in forbid):
        raise ValueError('non-user turns are already forbidden')
    return dict(name=name, turns=turns, targets=targets, forbid_life=list(forbid), no_events=no_events)


def cases():
    # Mark only unambiguous anchors. Unmarked predictions are not counted as false positives.
    return [
        case('murmur', '甲我甲我', '欸？|嗯……|唔。|😶', no_events=True, forbid=[1, 3]),
        case('colour', '我甲我', '哪一种？|湖蓝，或者杏黄。|杏黄！', no_events=True, forbid=[0, 2]),
        case('boxes', '我甲我', '我买了纸箱。|哪种？|扁的。后来又退了。',
             [(0, '买', [('actor', 0, '我'), ('theme', 0, '纸箱')], ''),
              (2, '退', [('actor', 0, '我'), ('theme', 0, '纸箱')], '')]),
        case('different', '甲我乙我', '我烤了面包。|🍃我煮了绿豆汤。|我蒸了米糕。|我没吃米糕。',
             [(0, '烤', [('actor', 0, '我'), ('theme', 0, '面包')], ''),
              (1, '煮', [('actor', 1, '我'), ('theme', 1, '绿豆汤')], ''),
              (3, '吃', [('actor', 3, '我'), ('theme', 3, '米糕')], 'negated')], [3]),
        case('withdraw', '我我', '我拿走了黄铜钥匙。|撤回上一句，我根本没拿。',
             [(0, '拿走', [('actor', 0, '我'), ('theme', 0, '黄铜钥匙')], 'revoked'),
              (1, '拿', [('actor', 1, '我')], 'negated')], [0, 1]),
        case('wrong-item', '我我甲', '我修了台灯。|说错了，我修的是吊扇。|难怪。',
             [(0, '修', [('theme', 0, '台灯')], 'revoked'),
              (1, '修', [('actor', 1, '我'), ('theme', 1, '吊扇')], '')], [0]),
        case('quote', '甲我我', '他怎么回的？|他说：“我喜欢雾天。”|我倒是害怕打雷。',
             [(1, '喜欢', [('experiencer', 1, '我'), ('theme', 1, '雾天')], 'quoted'),
              (2, '害怕', [('experiencer', 2, '我')], '')], [1]),
        case('counterfactual', '我甲我', '要是我买了吉他，就能带去露营了。|已经买啦？|我没买。',
             [(0, '买', [('actor', 0, '我'), ('theme', 0, '吉他')], 'hypothetical'),
              (2, '买', [('actor', 2, '我')], 'negated')], [0, 2]),
        case('address', '甲我甲', '我搬了那张矮桌。|放在哪儿啦？|塞进厨房了。',
             [(0, '搬', [('actor', 0, '我'), ('theme', 0, '那张矮桌')], ''),
              (2, '塞进', [('actor', 0, '我'), ('theme', 0, '那张矮桌'), ('location', 2, '厨房')], '')], [1]),
        case('change-owner', '甲我乙甲我', '我收了快递。|我还没收。|我只是替你们值个班。|你那个呢？|我联系了快递员。',
             [(0, '收', [('actor', 0, '我'), ('theme', 0, '快递')], ''),
              (1, '收', [('actor', 1, '我')], 'negated'),
              (4, '联系', [('actor', 4, '我'), ('theme', 4, '快递员')], '')], [1]),
        case('garden', '我甲' * 10,
             '我买了栀子花。|哪家店？|桥北那间。|带盆吗？|带了。|路上好拿吗？|还好。|听说桥上修路了。|'
             '公告说：“明天封路。”|那今天还行。|我没过桥。|绕的河堤？|对呀。|最近水位挺高。|'
             '要是下雨，我就打车。|好。|回到花的事，叶子有点黄。|浇过吗？|我刚浇了。|先观察几天吧。',
             [(0, '买', [('actor', 0, '我'), ('theme', 0, '栀子花')], ''),
              (8, '封路', [], 'quoted'), (10, '过', [('actor', 10, '我')], 'negated'),
              (14, '打车', [('actor', 14, '我')], 'hypothetical'),
              (18, '浇', [('actor', 18, '我'), ('theme', 0, '栀子花')], '')], [8, 10, 14]),
        case('ferry', '我甲' * 25,
             '我借了望远镜。|今晚去码头吗？|嗯，去看船。|最晚一班几点？|我查了时刻表。|有照片吗？|'
             '我没拍。|那我问问。|刚才说错了，望远镜是我自己的。|原来如此。|'
             '咱们坐几路车？|十八路。|我买了车票。|可以刷卡的。|知道啦。|有零钱吗？|'
             '没有。|我这儿有。|等我两分钟。|好。|'
             '顺路买点小吃吧。|想吃什么？|糯米卷。|我喜欢咸口。|我吃甜的。|分开装？|'
             '好啊。|要辣酱吗？|不要。|成。|'
             '快到站了。|风很大呢。|我带了围巾。|我也带了。|广播说：“今晚停航。”|真的？|'
             '我没听清。|要不问下站长？|要是停航，我就回家。|好。|'
             '原来只是北线。|那就好。|我看见码头的灯了。|漂亮吧。|还有只白鹭。|在哪儿？|'
             '红色浮标旁边。|带镜头了吗？|我拿出望远镜了。|借我瞧瞧。',
             [(0, '借', [('actor', 0, '我'), ('theme', 0, '望远镜')], 'revoked'),
              (6, '拍', [('actor', 6, '我')], 'negated'), (12, '买', [('theme', 12, '车票')], ''),
              (32, '带', [('theme', 32, '围巾')], ''), (34, '停航', [], 'quoted'),
              (38, '回家', [('actor', 38, '我')], 'hypothetical'),
              (48, '拿出', [('actor', 48, '我'), ('theme', 48, '望远镜')], '')], [0, 6, 34, 36, 38])
    ]


def stress():
    def turn(index, size):
        head = f'我吃了萝卜，又喝了牛奶。{index}🌙'
        return dict(speaker='user', text=head + '。' * (size - len(head)))
    return [[turn(i, size) for i, size in enumerate(sizes)]
            for sizes in ([255, 256, 257], [256] * 20)]


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def freeze():
    paths = ['scripts/recheck_guard36.py', 'scripts/test_recheck_guard36.py',
             's90_lanes/eval/data/train/rows.jsonl', 's90_lanes/eval/dataset.py', 's90_lanes/eval/api.py',
             's90_lanes/argument/weights.json', 's90_lanes/predicate/bio_guard.json',
             'baselines/s89_b/models/B.json', 'baselines/s89_b/lexicon.txt']
    paths.extend('s90_lanes/' + p for p in ('ranking.py', 'competition.json', 'segments.json', 'role_rank.json'))
    paths.extend('scripts/' + s + '.py' for s in ('research25', 'study_bio29', 'study_guard31',
                 'research_path14', 'research_frame_v3', 'research_slots16', 'research_links18'))
    for folder in ('s90_integrated', 'baselines/s89_b', 's90_lanes/predicate', 's90_lanes/predicate/data',
                   's90_lanes/argument', 's90_lanes/joint', 's90_lanes/crossturn', 's90_lanes/integration',
                   's90_lanes/research'):
        paths.extend(str(p.relative_to(ROOT)) for p in sorted((ROOT/folder).glob('*.py'))
                     if not p.name.startswith('test'))
    return dict(cases=cases(), stress_sha256=digest(stress()), routes=ROUTES,
                inputs={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in sorted(paths)})


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_views(output, turns):
    views = output['consumer_views']
    core = views['core']['events']
    require([e['predicate'] for e in core] == [e['predicate'] for e in output['events']], 'incomplete core')
    for group in ('core', 'life', 'attention', 'emotion'):
        require(all(any(e is frame for frame in core) for e in views[group]['events']), 'detached consumer')
    require(all(any(e is frame for frame in views['life']['events'])
                for e in views['emotion']['self_reports']), 'ungrounded emotion')
    for e in views['life']['events']:
        require(e['memory_eligible'] is True and turns[e['predicate'][0]]['speaker'] == 'user'
                and e['status'] == e['factuality'] == 'asserted' and not e['unresolved']
                and not any(e.get(k) for k in ('quoted', 'negated', 'hypothetical',
                                              'cancelled', 'retracted', 'revision_provenance')), 'unsafe life')
    frozen = digest(views)
    targets = [views, core, views['attention']['candidates']]
    if core:
        targets.extend([core[0], core[0]['arguments'], core[0]['predicate']])
        original = output['events'][0]['predicate'][0]
        output['events'][0]['predicate'][0] = -1
        require(digest(views) == frozen, 'mutable output linked to consumer')
        output['events'][0]['predicate'][0] = original
    for obj in targets:
        try:
            obj.clear()
        except TypeError:
            continue
        raise ValueError('mutable consumer')
    require(digest(views) == frozen, 'consumer mutation')


def measure(item, output):
    events = {tuple(e['predicate']): e for e in output['events']}
    proposals = {tuple(c['predicate']) for c in output['candidates']}
    pool = {(tuple(a['predicate']), a['role'], tuple(a['span'])) for a in output['argument_candidates']}
    life = {tuple(e['predicate']) for e in output['consumer_views']['life']['events']}
    n = Counter(events=len(events), life=len(life), forbidden_life=sum(t in item['forbid_life'] for t, _, _ in life))
    turns = item['turns']
    for p, e in events.items():
        for a in e['arguments']:
            t, start, end = a['span']
            text = turns[t]['text'].encode('utf-16-le')[2*start:2*end].decode('utf-16-le')
            if t < p[0] and a['role'] in ('actor', 'experiencer') and text in ('我', '本人', '我自己'):
                n['past_self'] += 1
                n['cross_speaker_self'] += int(turns[t]['speaker'] != turns[p[0]]['speaker'])
    if item['no_events']:
        n.update(negatives=1, correct_negative=int(not events))
    results = []
    for target in item['targets']:
        p = tuple(target['predicate'])
        event = events.get(p, {})
        n.update(targets=1, proposed=int(p in proposals), selected=int(bool(event)))
        actual = {(a['role'], tuple(a['span'])) for a in event.get('arguments', [])}
        hits = []
        for label, anchor in target['roles'].items():
            s = tuple(anchor)
            hit = (label, s) in actual
            offered = (p, label, s) in pool
            n.update(roles=1, available=int(offered), hits=int(hit))
            if s[0] < p[0]:
                n.update(history=1, history_available=int(offered), history_hits=int(hit))
            if hit:
                hits.append(label)
        flag = target['flag']
        marked = None
        if flag:
            marked = bool(event.get('cancelled') or event.get('retracted')) if flag == 'revoked' else event.get(flag) is True
            n[flag] += 1
            n[flag + '_detected'] += int(marked)
            n['risk_eligible'] += int(event.get('memory_eligible') is True)
        results.append(dict(predicate=p, selected=bool(event), hits=hits, flag_detected=marked, life=p in life))
    return dict(counts=n, targets=results, digest=digest([output[k] for k in ('events', 'triples', 'candidates',
                                                                            'argument_candidates', 'consumer_views')]))


def train_float():
    from scripts import research25 as study
    from s90_lanes.eval.dataset import read_rows
    rows = read_rows('train')
    training = {tuple(t['text'] for t in row['turns']) for row in rows}
    require(not any(tuple(t['text'] for t in x['turns']) in training for x in cases()), 'training overlap')
    return study.fit([(row, list(study.features(row['turns'], study.api.predict_candidates(row['turns']))))
                      for row in rows], 'typed')


def pair(turns, model=None):
    from scripts import study_guard31 as prototype
    from s90_lanes.predicate import api, bio_guard
    from s90_lanes.ranking import coefficients
    from s90_integrated import decode_dialogue

    first = deepcopy(turns)
    outputs = {}
    actual = []
    original = bio_guard.conflicts

    def trace(text, *args):
        actual.append(text)
        return original(text, *args)

    with patch.object(bio_guard, 'conflicts', trace):
        for route in ROUTES:
            out = decode_dialogue(turns, route=route)
            diagnostics = out['diagnostics']
            require(turns == first and diagnostics['route'] == out['provenance']['route'] == route
                    and not diagnostics['input_mutations'] and not diagnostics['missing_modules']
                    and diagnostics['selected'] == 'candidate' and not diagnostics['errors']
                    and diagnostics['stages'] == dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN'),
                    'unexpected route or degradation')
            if route == ROUTES[0]:
                require('bio_guard' not in diagnostics and not actual, 'guard active on reference')
            check_views(out, turns)
            outputs[route] = out
    ref, guard = outputs.values()
    info = guard['diagnostics']['bio_guard']
    reference = api.predict_engine_candidates(turns)
    require(len(reference) <= min(192, max(48, 4*len(turns))), 'predicate budget')
    counts = Counter(c['span'][0] for c in reference if ALT not in c['evidence'])
    expected = []
    used = skipped = 0
    for i in sorted(counts, reverse=True):
        if counts[i] >= 2:
            size = len(turns[i]['text'])
            if size > 256 or used + size > 4096:
                skipped += 1
            else:
                expected.append(i)
                used += size
    require(info['status'] == 'RUN' and info['decoded_turns'] == len(expected)
            and info['skipped_turns'] == skipped and actual == [turns[i]['text'] for i in reversed(expected)],
            'budget or order differs')
    counts = Counter(decoded=len(actual), skipped=skipped, chars=used, demoted=info['demoted'])
    require([c['predicate'] for c in ref['candidates']] == [c['predicate'] for c in guard['candidates']],
            'proposal set drift')
    if model is not None:
        require(not skipped, 'prototype has no budget')
        for route, arm in zip(ROUTES, ['reference', 'forced'], strict=True):
            decisions = []
            proposed = prototype.predict(turns, model=model, competition=coefficients('competition'),
                                         segments=coefficients('segments'), arm=arm, decisions=decisions)
            observed = outputs[route]['candidates']
            active = {tuple(c['predicate']) for c in observed if ALT not in c['evidence']}
            comparison = {tuple(c['span']) for c in proposed if ALT not in c['evidence']}
            counts['float_checked'] += len(proposed)
            counts['float_proposal_differences'] += len({tuple(c['span']) for c in proposed}
                                                        ^ {tuple(c['predicate']) for c in observed})
            counts['float_active_differences'] += len(active ^ comparison)
            cuts = {(tuple(c['predicate']), s.split(':')[-1]) for c in observed
                    for s in c['evidence'] if isinstance(s, str) and s.startswith('bio-forced-v1:')}
            counts['float_cut_differences'] += len(cuts ^ {(p, detail[0]) for p, detail in decisions[0].items()})
    return outputs, counts


def faults():
    from s90_integrated import decode_dialogue
    from s90_lanes.integration.api import analyze_dialogue
    from s90_lanes.predicate import bio_guard
    turns = cases()[3]['turns']
    primary = decode_dialogue(turns)
    facade = analyze_dialogue(turns)
    fields = ('events', 'triples', 'candidates', 'argument_candidates', 'entities')
    with patch.object(bio_guard, 'load_model', side_effect=ValueError('internal-only-36')):
        normal, broken = [decode_dialogue(turns, route=route) for route in ROUTES]
        shadow = decode_dialogue(turns, shadow_routes=list(ROUTES))
        view = analyze_dialogue(turns, dict(mode='shadow', bio_guard=True))
    d = broken['diagnostics']
    require(not normal['diagnostics']['errors'] and d['errors'] == {'predicate': 'ValueError'}
            and d['bio_guard'] == {'status': 'NOT_RUN'} and 'internal-only-36' not in json.dumps(d)
            and all(e['memory_eligible'] is False for e in broken['events'])
            and not broken['consumer_views']['life']['events'], 'unsafe fallback')
    checks = shadow['diagnostics']['integration']['shadows']
    require([r['status'] for r in checks] == ['RUN', 'NOT_RUN']
            and all(shadow[f] == primary[f] for f in fields)
            and all(view[f] == facade[f] for f in (*fields, 'consumer_views'))
            and view['diagnostics']['shadow']['status'] == 'FALLBACK', 'shadow changed primary')
    return dict(shadow=[r['status'] for r in checks], facade='FALLBACK', events=len(broken['events']),
                eligible=0, life=0)


def audit():
    pinned = PIN.read_bytes()
    require(digest(json.loads(pinned)) == digest(freeze()), 'freeze mismatch before run')
    model = train_float()
    records = {}
    totals = {r: Counter() for r in ROUTES}
    controls = Counter()
    for item in cases():
        outputs, counts = pair(item['turns'], model)
        controls.update(counts)
        records[item['name']] = {'controls': counts}
        for route, out in outputs.items():
            row = measure(item, out)
            totals[route].update(row['counts'])
            records[item['name']][route] = row
    budgets = [pair(turns)[1] for turns in stress()]
    fallback = faults()
    require(PIN.read_bytes() == pinned and digest(json.loads(pinned)) == digest(freeze()), 'freeze drift after run')
    return dict(freeze_sha256=sha256(pinned).hexdigest(), totals=totals, records=records,
                budgets=budgets, controls=controls, fault=fallback, extra_generative_calls=0)


if __name__ == '__main__':
    if sys.argv[1:] == ['--freeze']:
        with PIN.open('x', encoding='utf-8') as output:
            print(json.dumps(freeze(), ensure_ascii=False, sort_keys=True, indent=2), file=output)
        print(sha256(PIN.read_bytes()).hexdigest())
    elif not sys.argv[1:]:
        print(json.dumps(audit(), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True))
    else:
        raise SystemExit('expected --freeze or no arguments')
