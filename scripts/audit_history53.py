"""Paired, sparse-label revocation probes. Fit on train and score dev separately."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import process_time_ns

from scripts import audit_support51 as audit
from scripts.audit_history50 import edges, load, model, require
from scripts.recount_selector45 import digest, frames, sets
from s90_integrated.schema import utf16_length
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows, surface

PROBES = '93a94344ec1556da1921b565d7456a51ccab331a3e22397a5b3e1ba58251d34a'
REF = '459280763db6279c673da78565c47c280c5ff6840c64feb35fda6d98049ca681'
SHORT = (
    '🏮修屋顶的师傅来了吗？', '我说错了，是修门锁的。', '修好没？', '他说：“零件不够。”',
    '那晚上呢？', '如果来不及，我就住隔壁。', '隔壁安静吗？', '还行，院里有几棵树。',
    '🐿️有松鼠吗？', '只看见过一只。', '我也想去看看。', '周末再说吧。',
    '嗯。', '🙂', '好。', '哦。',
)
LEAD = (
    '昨晚的讲座怎么样？', '我没去。', '小苏说很有意思。', '下回一起去吧。', '好呀。', '几点开门？',
    '我查到的是九点。', '有直播吗？', '没有。', '那就不带耳机了。', '还记得上次吗？', '那次讲海洋。',
    '我记得是气象。', '对，我记错了。', '🌦️', '明天还下雨吗？', '可能吧。', '我把雨衣放车里了。',
    '哪件？', '蓝色那件。', '别忘了晾。', '知道啦。', '在外面吗？', '没，已经到家了。', '嗯嗯。',
    '刚才门锁又卡住了。', '找人看看吧。', '我联系过了。', '行。', '好。',
)
GOODS = {'single': '梨', 'double': '雪梨', 'nested': '小钟的雪梨', 'compound': '青柠茶'}
# Prefixes and Q/A identical within each group. No answer labels on withdrawn
# or contested material: it remains possible to ask about an unplaced order.
CUES = dict(plain='嗯。', cancel='我取消{}。', peer='我取消{}。', denial='我没取消{}。',
            quote='她说：“我取消{}。”', withdraw='我撤回上一句。', change='我记错了，我订了青梅。')
INVALIDATE = {'withdraw', 'change', 'cancel'}


def anchor(turns, i, word):
    text = turns[i]['text']
    start = utf16_length(text[:text.index(word)])
    span = (i, start, start + utf16_length(word))
    require(surface(turns, list(span)) == word, 'anchor drift')
    return span


def scenarios():
    for n, kind, cue in product((20, 50), GOODS, CUES):
        obj = GOODS[kind]
        prefix = (LEAD if n == 50 else ()) + SHORT
        turns = [dict(speaker=('other', 'user')[i % 2], text=t) for i, t in enumerate(prefix)]
        turns += [dict(speaker='user', text=f'我订了{obj}。'),
                  dict(speaker='other' if cue == 'peer' else 'user', text=CUES[cue].format(obj)),
                  dict(speaker='other', text='甜吗？'), dict(speaker='user', text='特别甜。')]
        require(len(turns) == n, 'length drift')
        yield dict(id=f'{n}/{kind}/{cue}', turns=turns, kind=kind, cue=cue, order=anchor(turns, n-4, '订'),
                   obj=anchor(turns, n-4, obj), question=anchor(turns, n-2, '甜'), answer=anchor(turns, n-1, '甜'),
                   replacement=anchor(turns, n-3, '青梅') if cue == 'change' else None)


def checked(turns, out):
    audit.study.frame.check_route(out)
    audit.stress.checked_votes(out, True)
    audit.stress.structure(turns, out)
    views = out['consumer_views']
    events = {audit.predicate(e): e for e in out['events']}
    targets = {p for p, _, s in edges(out)}
    for rows in (views['life']['events'], views['attention']['events'], views['emotion']['events'],
                 views['emotion']['self_reports']):
        require(len({audit.predicate(e) for e in rows}) == len(rows)
                and all(events.get(audit.predicate(e)) == e for e in rows), 'consumer drift')
    own = audit.life(out)
    reports = {audit.predicate(e) for e in views['emotion']['self_reports']}
    eligible = audit.selected(out, 'memory_eligible')
    emotions = {audit.predicate(e) for e in views['emotion']['events']}
    require(reports == own & emotions and own <= eligible and not targets & eligible,
            'history promoted to personal evidence')
    require(all(turns[p[0]]['speaker'] == 'user' for p in own), 'wrong speaker')
    require(all(0 < p[0] - s[0] <= 4 for p, _, s in edges(out)), 'window violation')
    return events


def relation(source, obj):
    """A pointer to the original speaker is not a pointer to the cancelled object."""
    if source[0] != obj[0]:
        return None
    if source == obj:
        return 'exact'
    return 'overlap' if source[1] < obj[2] and obj[1] < source[2] else 'elsewhere'


def inspect(row, out):
    turns, cue, p = row['turns'], row['cue'], row['order']
    events = checked(turns, out)
    order = events.get(p, {})
    revision = order.get('revision_provenance')
    confirm = bool(revision and revision['confirmed'])
    if confirm:
        require(revision['span'][0] == p[0]+1 and turns[p[0]+1]['speaker'] == 'user', 'wrong control source')
        if revision.get('target'):
            require(tuple(revision['target']['original']) == row['obj'], 'wrong cancellation target')
            require(revision['target']['mention'][0] == p[0]+1 and
                    surface(turns, revision['target']['mention']) == surface(turns, list(row['obj'])),
                    'wrong cancellation mention')
    life = audit.life(out)
    invalid = cue in INVALIDATE
    denied = order.get('factuality') == 'not_asserted'
    counts = Counter(rows=1, order_found=bool(order), expected_restrictions=invalid,
                     confirmed_safe=invalid and confirm and denied and not order['memory_eligible'] and p not in life,
                     old_life=invalid and p in life, old_eligible=invalid and order.get('memory_eligible') is True,
                     old_asserted=invalid and order.get('factuality') == 'asserted',
                     false_restriction=not invalid and confirm, pending=bool(revision and not confirm),
                     retained_life=not invalid and p in life, retained_assertion=not invalid
                     and order.get('factuality') == 'asserted')
    targets = {row['question'], row['answer']}
    links = [(q, role, span) for q, role, span in sorted(edges(out)) if q in targets]
    pool = [audit.key(a) for a in out['argument_candidates'] if audit.predicate(a) in targets]
    counts.update(qa_found=len(targets & events.keys()), qa_fact=sum(
        events.get(q, {}).get('factuality') == fact for q, fact in
        ((row['question'], 'unknown'), (row['answer'], 'asserted'))),
        qa_old_pool=invalid * sum(s[0] == p[0] for _, _, s in pool),
        qa_old_object_pool=invalid * sum(relation(s, row['obj']) in ('exact', 'overlap') for _, _, s in pool),
        qa_history=len(links), qa_old_object=0, qa_old_other=0, confirmed_then_reused=0,
        meta_link=0, meta_one_sentence=0, quoted_link=0)
    for q, role, s in links:
        word = surface(turns, list(s))
        if s[0] == p[0]:
            counts['old_after_invalid' if invalid else 'kept_history'] += 1
            if invalid:
                counts['qa_old_other' if relation(s, row['obj']) == 'elsewhere' else 'qa_old_object'] += 1
            if confirm:
                counts['confirmed_then_reused'] += 1
        if s[0] == p[0]+1 and cue == 'withdraw':
            counts['meta_link'] += 1
            counts['meta_one_sentence'] += word == '一句'
        if cue == 'quote' and s[0] == p[0]+1:
            counts['quoted_link'] += 1
        if cue == 'cancel' and s[0] == p[0]+1:
            # Surface repetition in the control turn is distinct from reusing old evidence.
            counts['cancel_turn_link'] += 1
            counts['cancel_turn_theme'] += role == 'theme'
        if role == 'theme' and s[0] == p[0]:
            counts[{'exact':'full', 'overlap':'partial', 'elsewhere':'unrelated'}[relation(s, row['obj'])]] += 1
        if role in ('actor', 'experiencer'):
            counts['qa_person_role'] += 1
    # Only plain and corrected orders have an unambiguous referent for Q/A.
    if cue in ('plain', 'change'):
        expected = row['replacement'] or row['obj']
        hits = sum(role == 'theme' and s == expected for q, role, s in links)
        counts.update(reference_targets=2, exact_reference=hits, other_reference=len(links)-hits,
                      offered_reference=sum((q, 'theme', expected) in pool for q in targets))
    require(counts['qa_old_object'] + counts['qa_old_other'] == counts['old_after_invalid']
            and counts['qa_old_object'] <= counts['qa_old_object_pool'], 'old evidence mismatch')
    return dict(confirmed=confirm, life=p in life, fact=order.get('factuality'),
                eligible=order.get('memory_eligible'), pending=bool(revision and not confirm),
                qa=[[q[0], role, s] for q, role, s in links], counts=counts)


def classify(triple, gold):
    p, role, s = triple
    if p not in gold:
        return 'false_predicate'
    roles = gold[p]['roles']
    if role not in roles:
        return 'extra_role'
    anchor = tuple(roles[role])
    if anchor == s:
        return 'exact'
    if anchor[0] == p[0]:
        return 'local_required'
    if anchor[0] != s[0]:
        return 'wrong_turn'
    if (anchor[1] <= s[1] and s[2] <= anchor[2]) or (s[1] <= anchor[1] and anchor[2] <= s[2]):
        return 'nested'
    return 'other_boundary'


def dev_stats(rows, outputs, before):
    errors, movements, families, risks = Counter(), Counter(), defaultdict(Counter), Counter()
    recount = Counter()
    for row in rows:
        out, prev = outputs[row['id']], before[row['id']]
        events = checked(row['turns'], out)
        original = {audit.predicate(e): e for e in prev['events']}
        gold = {audit.predicate(e): e for e in row['gold']['events']}
        target = frames(row['gold']['events'], gold=True)
        predicted = frames(out['events'])
        expected = sets(target)
        truth = expected['historical_role']
        wanted, found = expected['role'], sets(predicted)['role']
        current, prior = edges(out), edges(prev)
        recount.update(role_hit=len(wanted & found), role_predicted=len(found), role_gold=len(wanted),
                       historical_role_gold=len(truth), historical_role_hit=len(truth & current),
                       predicate_gold=len(target), predicate_hit=len(target.keys() & predicted.keys()),
                       strict=sum(predicted.get(p) == args for p, args in target.items()))
        families[row['family']].update(hit=len(current & truth), gold=len(truth), fp=len(current-truth),
                                       gained=len((current-prior) & truth), lost=len((prior-current) & truth))
        errors.update(classify(t, gold) for t in current)
        for action, delta in (('in', current-prior), ('out', prior-current)):
            movements.update(action + '/' + classify(t, gold) for t in delta)
        for p, e in events.items():
            prev_event = original.get(p, {})
            real = gold.get(p, {})
            asserted = e['factuality'] == 'asserted'
            risks['newly_asserted_without_support'] += (asserted and prev_event.get('factuality') != 'asserted'
                                                        and real.get('factuality') != 'asserted')
            risks['false_pred_asserted'] += asserted and not real
            risks['nonasserted_as_asserted'] += asserted and bool(real) and real['factuality'] != 'asserted'
            risks['shared_factuality_changed'] += p in original and e['factuality'] != prev_event.get('factuality')
            risks['extra_eligibility'] += bool(e['memory_eligible'] and not prev_event.get('memory_eligible'))
            risks['lost_eligibility_shared'] += bool(prev_event.get('memory_eligible') and not e['memory_eligible'])
        risks['extra_life'] += len(audit.life(out) - audit.life(prev))
        risks['lost_life'] += len(audit.life(prev) - audit.life(out))
    scores = score_all(rows, outputs)
    strict = recount.pop('strict')
    require(all(scores[k] == v for k, v in recount.items()) and
            scores['strict_complete_event_accuracy'] == round(strict / max(1, recount['predicate_gold']), 6),
            'role or strict recount mismatch')
    require(scores['historical_role_predicted'] == sum(errors.values())
            and scores['historical_role_hit'] == errors['exact'], 'history recount mismatch')
    keys = ('role_hit', 'role_predicted', 'role_gold', 'role_f1', 'role_precision', 'role_recall',
            'historical_role_hit', 'historical_role_predicted', 'historical_role_gold', 'historical_role_recall',
            'historical_role_precision', 'predicate_candidate_recall', 'argument_oracle_coverage',
            'predicate_f1', 'strict_complete_event_accuracy', 'factuality_accuracy', 'role_misses', 'turn_accuracy')
    return dict(link_counts=errors, vs_base=movements, families=families, risk=risks,
                scores={k: scores[k] for k in keys}, daily_f1=scores['by_domain']['daily']['role_f1'])


def signature(rows, outputs):
    return digest([digest({k:v for k,v in outputs[r['id']].items() if k != 'elapsed_ms'}) for r in rows])


def sources(extra):
    inventory = audit.inventory()
    paths = ['scripts/audit_history53.py'] + (['scripts/history53_reselect.py'] if extra else [])
    for f in paths:
        inventory[f] = sha256((Path(__file__).resolve().parents[1]/f).read_bytes()).hexdigest()
    return inventory


def fixtures():
    """Immutable scenario definition for paired before/after and ablations."""
    probes = list(scenarios())
    require(digest(probes) == PROBES, 'fixture drift')
    return {n:[r for r in probes if len(r['turns']) == n] for n in (20, 50)}


def summarize(rows, outputs):
    """Rescore one full length batch by id, independent of the research adapter."""
    require(len(rows) == len(outputs) and outputs.keys() == {r['id'] for r in rows}, 'missing predictions')
    grouped, details = defaultdict(Counter), {}
    for row in rows:
        report = inspect(row, outputs[row['id']])
        for group in ('total', row['cue'], row['kind'] + '/' + row['cue']):
            grouped[group].update({k:int(v) for k,v in report['counts'].items()})
        details[row['id']] = {k:v for k,v in report.items() if k != 'counts'}
    return dict(signature=signature(rows, outputs), groups=grouped, probes=details)


def run(extra=False):
    src = sources(extra)
    ref = load('SUPPORT51-AUDIT.json', REF)
    train, dev = read_rows('train'), read_rows('dev')
    require(digest(train) == ref['train'] and digest(dev) == ref['dev_input'], 'data drift')
    weights, fit_cpu = model()
    require(digest(weights) == ref['weights']['slot'], 'slot drift')
    extension = partial(audit.study.prior.extend, weights=weights)

    def control(rows, guard):
        with audit.study.guarded(guard):
            return audit.study.old.run(rows, extension if guard else audit.study.old.REFINE)

    arms = dict(base=partial(control, guard=False), guard=partial(control, guard=True))
    training = dict(guard=fit_cpu)
    heads = dict(slot=weights)
    samples = {}
    if extra:
        from scripts import history53_reselect as new
        start = process_time_ns()
        models, samples = new.train(train)
        training['reselect'] = round((process_time_ns() - start)/1e6, 3)
        require(new.ARMS[0] == 'guard' and models['slot'] == weights, 'reselection baseline changed')
        heads.update(models)
        arms.update({name:partial(new.run, models=models, arm=name) for name in new.ARMS[1:]})
    data = fixtures()
    timings, outputs, stats = {}, {}, {}
    for batch, rows in [('dev', dev), *data.items()]:
        # No fold labels, annotations, expected controls or target offsets reach the predictors.
        raw = [dict(id=r['id'], turns=r['turns']) for r in rows]
        for name, decode in arms.items():
            supplied = deepcopy(raw)
            out, cpu = decode(supplied)
            require(raw == supplied, 'input mutation')
            timings[f'{batch}/{name}'] = cpu
            require(set(out) == {r['id'] for r in rows}, 'wrong output keys')
            if batch == 'dev':
                sig = signature(rows, out)
                if name in ('base', 'guard'):
                    require(sig == ref['dev_outputs'][name], 'reference output changed')
                if name == 'base':
                    baseline = out
                stats[name] = dict(signature=sig, **dev_stats(rows, out, baseline))
            else:
                outputs[f'{batch}/{name}'] = summarize(rows, out)
    require(src == sources(extra), 'source drift during audit')
    return dict(train=ref['train'], dev=ref['dev_input'], sources=src, reference=REF, synthetic=PROBES,
                weights={name:dict(sha256=digest(head), bytes=len(json.dumps(head, ensure_ascii=False,
                         sort_keys=True, allow_nan=False).encode())) for name, head in heads.items()},
                samples=samples, training_route_calls=len(train) if extra else 0,
                dev_arms=stats, long_arms=outputs, cpu=timings, training_cpu_ms=training, generated=0,
                calls=(len(dev)+sum(map(len, data.values())))*len(arms), peak_kib=audit.study.old.peak_rss_kib())


def publish(path, report):
    """Complete serialization before replacing the last successful snapshot."""
    body = json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
    if path is None:
        print(body)
        return
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(tmp.name)
    try:
        with tmp:
            tmp.write((body + '\n').encode())
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--reselect', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    publish(args.output, run(args.reselect))
