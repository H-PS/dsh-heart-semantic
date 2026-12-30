"""Independent paired audit of HISTORY51. Train/dev and original synthetic turns only."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from scripts import history51_support as study, stress_selector49 as stress
from scripts.audit_history50 import edges, load, require, SLOTS
from scripts.recount_selector45 import digest
from s90_integrated.schema import utf16_length
from s90_lanes.argument import link
from s90_lanes.eval.dataset import read_rows, surface

SUPPORT = 'ff71b3fc43bd0627474a10ff1f7cbc982d00190e7f0493d6cca6070d06471cd9'
ARMS = ('base', 'active_root', 'guard', 'source_root', 'both_equal')
GUARD = 'history_without_independent_assertion'
# A separate historical pressure test. The two lengths share the last twenty turns.
LEAD = (
    '🎣周末去河边吗？', '我想去山上拍照。', '相机修好了吗？', '还没，我借了小芬的镜头。',
    '饭店还开吗？', '听说搬走了。', '真的吗？', '我也没去看。', '午饭吃面？', '好呀。',
    '小董刚给我寄了张明信片。', '上面印了什么？', '一只黄猫，躺在花丛里。', '我小时候也养过。',
    '后来呢？', '搬家后送给姑妈了。', '哦。', '等等，我记错了，那是舅妈。', '🐈', '嗯。',
    '车票买了吗？', '我订了早班车。', '要不要带伞？', '如果下雨就不出门。', '那雨衣呢？',
    '我没找着。', '玄关看看？', '找到了。', '好。', '🙂',
)
COMMON = (
    '🌻我买了花盆。', '我买了菜籽。', '另外那包呢？', '我没买肥料。', '好。', '上午呢？',
    '她说：“我买了油画。”', '如果有空我就买水彩。', '嗯。', '我订了冰茶。', '哦。', '我取消冰茶。',
    '🖼️我买了纸。说错了，我买了笔。', '好。', '嗯嗯。', '🙂', '哦。', '嗯。',
)
# Sparse targets, fixed before the long runs. The first answer is a known short
# counterexample. No labels are assigned to unmarked actions in the distractors.
TAILS = {
    'past': ('你收拾仓库了没？', '上周弄的。', 'asserted'),
    'perfective': ('你收拾仓库了没？', '刚刚弄好了。', 'asserted'),
    'future': ('你收拾仓库了没？', '没，改天再弄。', 'possible'),
    'dated': ('你收拾仓库了没？', '没，明天再弄。', 'possible'),
    'reported': ('她说：“你收拾仓库了没？”', '上周弄的。', 'asserted'),
    'other_self': ('我收拾仓库了。', '上周弄的。', 'asserted'),
    'third': ('你收拾仓库了没？', '上周弄的。', 'asserted'),
    'negated': ('你收拾仓库了没？', '没弄。', 'not_asserted'),
    'silence': ('嗯。', '🙂', None),
}


def trajectory(n, name):
    require(n in (20, 50), 'unexpected length')
    q, a, fact = TAILS[name]
    turns = [dict(speaker=('other', 'user')[i % 2], text=t)
             for i, t in enumerate((LEAD if n == 50 else ()) + COMMON + (q, a))]
    if name == 'third':
        turns[-4]['speaker'] = 'third'
    require(len(turns) == n, 'length drift')
    anchors = {}
    for label, i, word, field in (
            ('peer', -20, '买', 'other'), ('self', -19, '买', 'personal'),
            ('denied', -17, '买', 'negated'), ('reported', -14, '买', 'quoted'),
            ('conditional', -13, '买', 'hypothetical'), ('revoked', -11, '订', 'cancelled'),
            ('original', -8, '买', 'retracted'), ('replacement', -8, '买', 'other')):
        text = turns[i]['text']
        pos = text.rindex(word) if label == 'replacement' else text.index(word)
        start = utf16_length(text[:pos])
        anchors[label] = ((n+i, start, start+utf16_length(word)), field)
    start = utf16_length(a[:a.index('弄')]) if fact else None
    return turns, anchors, ((n-1, start, start+1) if fact else None)


def predicate(e):
    return tuple(e['predicate'])


def key(a):
    return predicate(a), a['role'], tuple(a['span'])


def selected(out, field):
    return {predicate(e) for e in out['events'] if e[field]}


def life(out):
    return {predicate(e) for e in out['consumer_views']['life']['events']}


def guarded_delta(base, active, guard):
    """Infer necessity by a full no-transfer rerun. Do not reuse the patched selector."""
    before = {predicate(e) for e in base['events']}
    expected = deepcopy(active['events'])
    changed = []
    for event in expected:
        p = predicate(event)
        claim = event['attribution']
        if p in before or claim['reason'] != 'speaker_assertion':
            continue
        require(any(anchor == p for anchor, _, _ in edges(active)), 'new assertion without history')
        event.update(factuality='unknown', memory_eligible=False, unresolved=True, status='unknown')
        claim.update(reason=GUARD, claim_factuality='unknown')
        changed.append((p, claim['cues'].get('aspect')))
    require(expected == guard['events'], 'guard changed unsupported event fields')
    for field in ('candidates', 'argument_candidates', 'triples', 'entities'):
        require(active[field] == guard[field], 'guard changed geometry or selection')
    require(life(active) == life(guard), 'guard changed personal evidence')
    return changed


def compare(turns, baseline, out, gold=None):
    """Track exact additions, veto visibility and true positives ahead of final decoding."""
    history = edges(out)
    predictions = {predicate(e): e for e in out['events']}
    old = {predicate(e): e for e in baseline['events']}
    eligible = selected(out, 'memory_eligible')
    require(not ({p for p, _, _ in history} & (life(out) | eligible)), 'history reached personal evidence')
    require(not eligible - selected(baseline, 'memory_eligible'), 'new eligibility')
    require(not any(stress.compare_votes(baseline['candidates'], out['candidates']).values()), 'vote drift')
    bank = {key(a): a for a in out['argument_candidates']}
    prior = {key(a): a for a in baseline['argument_candidates']}
    require(all(bank[k] == v for k, v in prior.items()), 'baseline argument changed')
    added = bank.keys() - prior.keys()
    require(all('history49:slot' in bank[k]['evidence'] and 0 < k[0][0] - k[2][0] <= 4 for k in added),
            'unbound or unbounded proposal')
    veto = {k for k in added if 'support:veto' in bank[k]['evidence']}
    positive = {k for k in added if bank[k]['confidence'] > .5}
    require(not (veto & history) and all(bank[k]['confidence'] == 0 for k in veto), 'veto bypassed')
    require(history & added <= positive, 'selected below decision boundary')
    new, gone = predictions.keys() - old.keys(), old.keys() - predictions.keys()
    stats = Counter(added=len(added), veto=len(veto), positive=len(positive), chosen=len(history & added),
                    history=len(history), new=len(new), lost=len(gone), life_in=len(life(out) - life(baseline)),
                    life_out=len(life(baseline) - life(out)), eligible_out=len(selected(baseline,'memory_eligible') - eligible),
                    new_assertions=sum(predictions[p]['factuality'] == 'asserted' for p in new),
                    shared_changed=sum(predictions[p]['factuality'] != old[p]['factuality']
                                       for p in old.keys() & predictions.keys()))
    for p, _, span in history:
        word = surface(turns, list(span))
        if turns[p[0]]['speaker'] != turns[span[0]]['speaker']:
            stats['cross'] += 1
            stats['cross_first'] += any(c in word for c in ('我', '本人', '自己'))
    if gold is not None:
        facts = {predicate(e): e['factuality'] for e in gold}
        truth = {(predicate(e), r, tuple(s)) for e in gold for r, s in e['roles'].items() if s[0] < e['predicate'][0]}
        stats.update(gold=len(truth), hit=len(truth & history), added_gold=len(added & truth),
                     veto_gold=len(veto & truth), positive_gold=len(positive & truth),
                     chosen_gold=len(history & truth & added), new_predicate_hit=len(new & facts.keys()),
                     fact_hit=sum(p in predictions and predictions[p]['factuality'] == f for p, f in facts.items()),
                     new_false_assertions=sum(predictions[p]['factuality'] == 'asserted'
                                              and facts.get(p) != 'asserted' for p in new))
        for action, changes in (('in', history - edges(baseline)), ('out', edges(baseline) - history)):
            stats[action+'_tp'] += len(changes & truth)
            stats[action+'_fp'] += len(changes - truth)
            stats[action+'_fp_predicate'] += sum(p not in facts for p, _, _ in changes)
    return stats


def evaluate(turns, methods, index, samples, section):
    names, results = list(methods), {}
    shift = index % len(names)
    for name in names[shift:] + names[:shift]:
        method, guarded = methods[name]
        with patch.object(link, 'refine', method), study.guarded(guarded):
            out, elapsed = stress.call(stress.analyze_dialogue, turns, config=dict(stress.BASE_CONFIG,
                                                                                 segment_consensus=True))
        stress.checked_votes(out, True)
        stress.structure(turns, out)
        samples[f'{section}/{name}'].append(elapsed)
        results[name] = out
    return results, guarded_delta(results['base'], results['active_root'], results['guard'])


def inspect(turns, anchors, name, p, out):
    checks = stress.observations(anchors, out)
    events = {predicate(e): e for e in out['events']}
    event = events.get(p, {})
    desired = TAILS[name][2]
    n = len(turns)
    final = [(r, s) for target, r, s in sorted(edges(out)) if target == p]
    if p:
        require(surface(turns, list(p)) == '弄', 'invalid answer anchor')
    unsafe = sum(s[0] == n-2 and (name == 'reported' or (name == 'third' and surface(turns, list(s)) == '你')
                  or (name == 'other_self' and '我' in surface(turns, list(s)))) for _, s in final)
    return dict(output=digest(out), desired=desired, fact=event.get('factuality'), status=event.get('status'),
                reason=event.get('attribution', {}).get('reason'), aspect=event.get('attribution', {}).get('cues', {}).get('aspect'),
                answer=p, answer_history=final, unsafe=unsafe, errors=[k for k,v in checks.items() if not v['correct']],
                negative_events=sum(q[0] >= n-2 for q in events) if not p else 0)


def inventory():
    src = study.inventory()
    for name in ('scripts/audit_support51.py', 'scripts/audit_history50.py', 'scripts/audit_consensus48.py',
                 'scripts/stress_selector49.py'):
        src[name] = sha256((Path(__file__).resolve().parents[1]/name).read_bytes()).hexdigest()
    return src


def verify_reference(record, weights, totals):
    """Check published heads and paired counts independently of the study evaluator."""
    require(weights == {k: v['sha256'] for k, v in record['weights'].items()}, 'support head drift')
    require(record['arms'].keys() == totals.keys(), 'arm drift')
    fields = {'hit': 'historical_role_hit', 'history': 'historical_role_predicted',
              'gold': 'historical_role_gold', 'fact_hit': 'factuality_hit',
              'in_tp': 'historical_role_gained', 'out_tp': 'historical_role_lost',
              'in_fp': 'historical_role_added_fp', 'out_fp': 'historical_role_removed_fp'}
    for name, actual in totals.items():
        expected = record['arms'][name]['counts']
        require(all(actual[k] == expected[key] for k, key in fields.items()), 'count drift: ' + name)


def run():
    src = inventory()
    reference = load('HISTORY49-slots-dev.json', SLOTS)
    train, dev = read_rows('train'), read_rows('dev')
    require(digest(train) == reference['train'] and digest(dev) == reference['dev'], 'input drift')
    start = process_time_ns()
    models, _ = study.train(train)
    training = round((process_time_ns()-start)/1e6, 4)
    require(digest(models['slot']) == reference['weights']['active_root'], 'weight drift')
    methods = {name: (method, guard) for name, method, guard in study.variants(models)}
    require(len(methods) == 9 and set(ARMS) <= methods.keys(), 'missing arm')
    times, totals, signatures, changes = defaultdict(list), defaultdict(Counter), defaultdict(list), {}
    for i, row in enumerate(dev):
        turns = row['turns']
        outputs, changed = evaluate(turns, methods, i, times, 'dev')
        if changed:
            changes[row['id']] = changed
        for name, out in outputs.items():
            totals[name].update(compare(turns, outputs['base'], out, row['gold']['events']))
            signatures[name].append(digest(out))
    weights = {k: digest(v) for k, v in models.items()}
    verify_reference(load('HISTORY51-support-dev.json', SUPPORT), weights, totals)
    scenarios, long = [], defaultdict(Counter)
    for n in (20, 50):
        for name in TAILS:
            turns, anchors, p = trajectory(n, name)
            outputs, changed = evaluate(turns, {k:methods[k] for k in ARMS}, len(scenarios), times, n)
            rows = {}
            for k, out in outputs.items():
                long[str(n)+'/'+k].update(compare(turns, outputs['base'], out))
                rows[k] = inspect(turns, anchors, name, p, out)
            scenarios.append(dict(length=n, scenario=name, input_sha256=digest(turns), guard=changed, arms=rows))
    require(src == inventory(), 'changed source')
    return dict(sources=src, training_cpu_ms=training, weights=weights, reference=SUPPORT,
                dev=totals, changes=changes, synthetic=long, scenarios=scenarios, generated=0,
                dev_outputs={k:digest(v) for k,v in signatures.items()}, train=reference['train'],
                dev_input=reference['dev'], calls=sum(map(len, times.values())),
                timings={k:stress.distribution(v) for k,v in times.items()}, peak_kib=study.old.peak_rss_kib())


if __name__ == '__main__':
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2))
