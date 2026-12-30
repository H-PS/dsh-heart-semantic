"""Dev-only paired audit. Run python -B -m scripts.audit_guard35 from the project root."""
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from math import ceil
from pathlib import Path
from platform import python_version
import subprocess
import sys
from time import perf_counter_ns, process_time_ns

from s90_integrated import decode_dialogue
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'reports/s90-final/v3/GUARD31.json'
MODEL = ROOT / 's90_lanes/predicate/bio_guard.json'
ROUTES = {'reference': 's90-engine', 'forced': 's90-engine-guard'}
ALT = 'fusion:alternative'


def manifest():
    # Restrict input hashing to the dev file, audit, runtime code and assets.
    files = [ARCHIVE, MODEL, Path(__file__).resolve(), ROOT / 's90_lanes/eval/data/dev/rows.jsonl',
             ROOT / 'baselines/s89_b/lexicon.txt', ROOT / 'baselines/s89_b/lattice.py',
             ROOT / 's90_lanes/ranking.py', ROOT / 's90_lanes/eval/api.py',
             ROOT / 's90_lanes/eval/dataset.py', ROOT / 's90_lanes/argument/weights.json']
    files.extend(ROOT / f's90_lanes/{name}.json' for name in ('competition', 'role_rank', 'segments'))
    for folder in ('s90_integrated', 's90_lanes/predicate', 's90_lanes/predicate/data',
                   's90_lanes/argument', 's90_lanes/crossturn', 's90_lanes/integration',
                   's90_lanes/research', 's90_lanes/joint'):
        files.extend(p for p in (ROOT / folder).glob('*.py') if not p.name.startswith('test'))
    return {str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in files}


def ratio(n, d):
    return round(n/d, 6) if d else 0.


def observe(row, result, arm, model_hash):
    d = result['diagnostics']
    if (d['errors'] or d['missing_modules'] or d['input_mutations'] or d['selected'] != 'candidate'
            or d['stages'] != dict.fromkeys(('predicate', 'argument', 'crossturn', 'joint'), 'RUN')
            or d['route'] != ROUTES[arm] or result['provenance']['route'] != ROUTES[arm]):
        raise ValueError('degraded or wrong route')
    info = d.get('bio_guard')
    if arm == 'forced':
        if not info or info['status'] != 'RUN' or info['model_sha256'] != model_hash:
            raise ValueError('unverified guard')
    elif info is not None:
        raise ValueError('guard in reference')
    proposals = {}
    for c in result['candidates']:
        p = tuple(c['predicate'])
        if p in proposals:
            raise ValueError('duplicate predicate')
        proposals[p] = c['evidence']
    gold = {tuple(e['predicate']): e for e in row['gold']['events']}
    events = {tuple(e['predicate']): e for e in result['events']}
    needed = {(p, k, tuple(span)) for p, e in gold.items() for k, span in e['roles'].items()}
    actual = {(p, a['role'], tuple(a['span'])) for p, e in events.items() for a in e['arguments']}

    def triples(key):
        items = result[key]
        unique = {(tuple(a['predicate']), a['role'], tuple(a['span'])) for a in items}
        if len(unique) != len(items):
            raise ValueError('duplicate triple')
        return unique

    if triples('triples') != actual:
        raise ValueError('inconsistent role output')
    pool = triples('argument_candidates')
    missing = needed - actual
    extra = actual - needed
    loose = (gold.keys() & events.keys()) - {p for p, _, _ in missing}
    strict = loose - {p for p, _, _ in extra}
    historical = {x for x in needed | actual | pool if x[0][0] > x[2][0]}
    slots = {x[:2] for x in needed & historical}
    n = Counter(predicate_gold=len(gold), predicate_predicted=len(events), predicate_hit=len(gold.keys() & events),
                predicate_candidates_hit=len(gold.keys() & proposals), candidates=len(proposals),
                argument_oracle_hit=len(needed & pool), arguments=len(pool), history_pool=len(pool & historical),
                history_available=len(needed & pool & historical), role_hit=len(needed & actual),
                role_gold=len(needed), role_predicted=len(actual), historical_role_gold=len(needed & historical),
                historical_role_hit=len(needed & actual & historical), historical_role_predicted=len(actual & historical),
                negative=int(not gold), negative_ok=int(not gold and not events), refused=int(bool(gold) and not events),
                complete=len(loose), strict=len(strict), false_eligible=sum(
                    bool(e['memory_eligible']) and not gold.get(p, {}).get('memory_eligible') for p, e in events.items()))
    for field in ('source', 'factuality', 'memory_eligible'):
        n[field] = sum(e[field] == events[p][field] for p, e in gold.items() if p in events)
    for field in ('negated', 'quoted', 'hypothetical'):
        truth, output = ({p for p, e in records.items() if e[field] is True} for records in (gold, events))
        n[field + '_gold'] = len(truth)
        n[field + '_predicted'] = len(output)
        n[field + '_hit'] = len(truth & output)
    for key in missing & historical:
        n['fn_' + ('predicate' if key[0] not in events else 'pool' if key not in pool else 'choice')] += 1
    for key in extra & historical:
        n['fp_' + ('predicate' if key[0] not in gold else 'span' if key[:2] in slots else 'extra')] += 1
    return n, proposals, set(gold), set(events), needed, actual, pool


def contrast(before, after, info):
    _, proposals, gold, was, expected, old, pool = before
    _, revised, _, now, _, new, revised_pool = after
    if list(proposals) != list(revised):
        raise ValueError('proposal geometry changed')
    cuts = {}
    prefix = info['policy'] + ':'
    for p, tags in revised.items():
        if tags == proposals[p]:
            continue
        if (ALT in proposals[p] or tags[:-2] != proposals[p] or len(tags) < 2
                or tags[-1] != ALT or not tags[-2].startswith(prefix)):
            raise ValueError('unexpected promotion or evidence change')
        cuts[p] = tags[-2][len(prefix):]
    if info['demoted'] != len(cuts):
        raise ValueError('cut count disagrees')
    changes = Counter(demoted=len(cuts), demoted_gold=len(cuts.keys() & gold),
                      indirect_predicate_loss=len((was - now) - cuts.keys()),
                      indirect_role_loss=len([p for p, _, _ in old - new if p not in cuts]),
                      removed_history_fp=sum(p[0] > s[0] for p, _, s in old - new - expected))
    for name, base, changed, truth in [('predicate', was, now, gold), ('role', old, new, expected),
                                       ('pool', pool, revised_pool, expected)]:
        changes.update({name + '_lost_tp': len((base - changed) & truth),
                        name + '_gained_tp': len((changed - base) & truth),
                        name + '_removed_fp': len(base - changed - truth),
                        name + '_added_fp': len(changed - base - truth)})
    return changes, Counter(cuts.values())


def sensitivity(family):
    """Swap whole family labels. Families with identical sufficient counts cancel."""
    def vector(counts):
        return counts['role_hit'], counts['role_predicted']
    support = sum(pair['reference']['role_gold'] for pair in family.values())
    vectors = [(vector(pair['reference']), vector(pair['forced'])) for pair in family.values()]
    active = [(a, b) for a, b in vectors if a != b]
    if len(active) > 16:
        raise ValueError('unexpected number of dev families')
    same = [a for a, b in vectors if a == b]
    def difference(signs):
        x, y = [], []
        for (a, b), swap in zip(active, signs, strict=True):
            x.append(b if swap else a)
            y.append(a if swap else b)
        def micro(group):
            return ratio(sum(2*h for h, _ in group), support + sum(n for _, n in group))
        return round(micro(same+y) - micro(same+x), 6)
    seen = difference([False] * len(active))
    extreme = sum(abs(difference(signs)) >= abs(seen) for signs in product((False, True), repeat=len(active)))
    return dict(active_families=len(active), observed_delta=seen, extreme=extreme,
                assignments=2**len(active), two_sided_fraction=ratio(extreme, 2**len(active)))


def verify(n, metrics, archive):
    recomputed = {k: n[k] for k in ('predicate_gold', 'predicate_predicted', 'predicate_hit',
        'predicate_candidates_hit', 'role_hit', 'role_gold', 'role_predicted', 'argument_oracle_hit',
        'historical_role_hit', 'historical_role_gold', 'historical_role_predicted', 'negative', 'refused')}
    recomputed.update(complete_event_accuracy=ratio(n['complete'], n['predicate_gold']),
                      strict_complete_event_accuracy=ratio(n['strict'], n['predicate_gold']),
                      negative_accuracy=ratio(n['negative_ok'], n['negative']),
                      refusal_rate=ratio(n['refused'], metrics['samples']-n['negative']))
    for field in ('source', 'factuality', 'memory_eligible'):
        recomputed[field+'_accuracy'] = ratio(n[field], n['predicate_gold'])
    for field in ('predicate', 'role', 'historical_role', 'negated', 'quoted', 'hypothetical'):
        recomputed[field+'_f1'] = ratio(2*n[field+'_hit'], n[field+'_gold'] + n[field+'_predicted'])
    for k, v in recomputed.items():
        if v != metrics[k]:
            raise ValueError('independent mismatch: ' + k)
    checks = {k: metrics[k] for k in archive if k in metrics}
    checks.update(predicate_offered=n['predicate_candidates_hit'], history_gold=n['historical_role_gold'],
                  false_eligible=n['false_eligible'], domain_f1={k: v['role_f1'] for k, v in metrics['by_domain'].items()},
                  history={cat: {k[3:]: n[k] for k in n if k.startswith(cat+'_')} for cat in ('fp', 'fn')})
    for k, v in checks.items():
        if v != archive[k]:
            raise ValueError('archive mismatch: ' + k)
    if n['history_pool'] != archive['past']['pool'] or n['history_available'] != archive['past']['available']:
        raise ValueError('archive historical candidate mismatch')
    return sorted(checks)


def digest(result):
    selected = {k: result[k] for k in ('events', 'triples', 'candidates', 'argument_candidates')}
    return sha256(json.dumps(selected, sort_keys=True, allow_nan=False).encode()).hexdigest()


def profile(arm):
    # Fresh interpreter for each arm. Account for lazy model fitting separately.
    import resource
    rows = read_rows('dev')
    route = ROUTES[arm]
    start = perf_counter_ns()
    decode_dialogue(rows[0]['turns'], route=route)
    first = (perf_counter_ns() - start) / 1e6
    cpu, wall, hashes = [], [], []
    for row in rows:
        start = perf_counter_ns()
        tick = process_time_ns()
        result = decode_dialogue(row['turns'], route=route)
        cpu.append(process_time_ns() - tick)
        wall.append(perf_counter_ns() - start)
        hashes.append(digest(result))
    def stat(times):
        return dict(ms=[round(sorted(times)[ceil(len(times)*q)-1] / 1e6, 4) for q in (.5,.95,.99)],
                    per_second=round(len(times)*1e9/sum(times), 2))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(cpu=stat(cpu), wall=stat(wall), first_wall_ms=round(first, 4),
                peak_rss_kib=peak // 1024 if sys.platform == 'darwin' else peak, hashes=hashes)


def audit():
    pinned = manifest()
    model_hash = pinned[str(MODEL.relative_to(ROOT))]
    archive = json.loads(ARCHIVE.read_bytes())['dev']
    rows = read_rows('dev')
    timing, runs, totals, family = {}, {}, {}, defaultdict(dict)
    # Launch both children before materialising predictions in this process,
    # so the second child's RSS cannot inherit the first arm's result cache.
    for arm in ROUTES:
        command = f'from scripts.audit_guard35 import profile, json; print(json.dumps(profile({arm!r})))'
        timing[arm] = json.loads(subprocess.check_output([sys.executable, '-B', '-c', command], cwd=ROOT))
    for arm, route in ROUTES.items():
        runs[arm] = []
        for row in rows:
            turns = deepcopy(row['turns'])
            result = decode_dialogue(turns, route=route)
            if turns != row['turns']:
                raise ValueError('input mutation')
            runs[arm].append(result)
        if timing[arm].pop('hashes') != list(map(digest, runs[arm])):
            raise ValueError('timed replay drift')
        totals[arm] = Counter()
    metrics = {arm: score_all(rows, outputs) for arm, outputs in runs.items()}
    changes, cuts, examples, budget = Counter(), Counter(), {}, Counter()
    for i, row in enumerate(rows):
        observations = []
        counts = {}
        for arm, results in runs.items():
            observation = observe(row, results[i], arm, model_hash)
            observations.append(observation)
            counts[arm] = observation[0]
            totals[arm].update(observation[0])
            family[row['family']].setdefault(arm, Counter()).update(observation[0])
        info = runs['forced'][i]['diagnostics']['bio_guard']
        delta, by_role = contrast(*observations, info)
        changes.update(delta)
        cuts.update(by_role)
        budget.update(decoded=info['decoded_turns'], skipped=info['skipped_turns'])
        examples[row['id']] = dict(family=row['family'], domain=row['domain'], counts=counts,
                                   changes={k:v for k,v in delta.items() if v}, cut_roles=by_role)
    families = {name: {k: ratio(2*c['role_hit'], c['role_gold']+c['role_predicted']) for k,c in group.items()}
                for name,group in family.items()}
    checked = {arm: verify(totals[arm], metrics[arm], archive[arm]) for arm in ROUTES}
    if (dict(cuts) != archive['forced']['veto']['by_role']
            or sum(f['forced'] > f['reference'] for f in families.values()) != archive['forced']['up']
            or sum(f['forced'] < f['reference'] for f in families.values()) != archive['forced']['down']):
        raise ValueError('archive cuts or family drift')
    if pinned != manifest():
        raise RuntimeError('runtime input drift')
    return dict(split='dev', engine_version=runs['forced'][0]['engine_version'], python=python_version(),
                routes=ROUTES, model_bytes=MODEL.stat().st_size, inputs=pinned, metrics=metrics, timing=timing,
                archive_fields=checked, counts=totals, deltas=changes, budget=budget, cuts=cuts,
                family_f1=families, family_swap=sensitivity(family), by_dialogue=examples,
                extra_generative_calls=0)


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, allow_nan=False))
