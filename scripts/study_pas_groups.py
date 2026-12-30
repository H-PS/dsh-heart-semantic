"""Independent reranking probe. Replay only admitted materials from PAS91 synthetic packets."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import resource
from time import perf_counter_ns

from scripts.benchmark_pas91 import cases, run_case, train_counter, serialize
from s90_integrated.schema import utf16_length

ARMS = ('ordered', 'prefix', 'history', 'diverse', 'oracle')
BUDGETS = (64, 96, 128, 160, 512)


def packet_from(case, count):
    captured = {}
    def record(payload):
        captured[sha256(payload.encode()).hexdigest()] = payload
        return count(payload)
    actual, _ = run_case(case, 'full', record)
    packet = json.loads(captured[actual['sha256']])
    groups = packet['context']
    assert all(('life' in g) == ('mood' in g) for g in groups)
    assert len(groups) <= 11 and sum(utf16_length(t) for g in groups for t in g.values()) <= 256
    assert actual['tokens'] < 512
    return packet['messages'][0]['content'], groups


def replay(text, groups, count, budget, arm):
    """Fixed original output order. Vary only group priority and the admissible subset."""
    calls = 0
    def cost(indices):
        nonlocal calls
        calls += 1
        return count(serialize(text, [groups[i] for i in sorted(indices)]))
    order = list(range(len(groups)))
    history = [i for i, group in enumerate(groups) if {'memory', 'association'} & group.keys()]
    pair = [i for i, group in enumerate(groups) if 'life' in group]
    selected = []
    tokens = cost(selected)
    assert tokens <= budget
    if arm == 'oracle':
        # Exhaustive upper bound maximizing source-class coverage with priority anchors.
        def rank(ids, size):
            kinds = {k for i in ids for k in groups[i]}
            return (bool(set(history[:1]) & set(ids)), bool(set(pair) & set(ids)), len(kinds),
                    sum(len(groups[i]) for i in ids), len(set(history) & set(ids)), -size)
        best = rank([], tokens)
        for mask in range(1, 1 << len(groups)):
            trial = [i for i in order if mask & (1 << i)]
            size = cost(trial)
            if size <= budget and (score := rank(trial, size)) > best:
                selected, tokens, best = trial, size, score
    else:
        priority = order
        if arm == 'history':
            priority = history[:1] + pair + history[1:] + [i for i in order if i not in history + pair]
        if arm == 'diverse':
            # Avoid losing a second distinct history channel to either profile.
            first_per_kind = {}
            for i in history:
                first_per_kind.setdefault(next(iter(groups[i])), i)
            head = history[:1] + pair + list(first_per_kind.values())[1:]
            priority = head + [i for i in order if i not in head]
        for i in priority:
            trial = selected + [i]
            size = cost(trial)
            if size <= budget:
                selected, tokens = trial, size
            elif arm == 'prefix':
                break
    chosen = [groups[i] for i in sorted(selected)]
    payload = serialize(text, chosen)
    kinds = Counter(k for g in chosen for k in g)
    assert kinds['life'] == kinds['mood']
    return dict(tokens=tokens, calls=calls, kinds=len(kinds), materials=sum(kinds.values()),
                history=kinds['memory'] + kinds['association'], pairs=kinds['life'],
                profile=kinds['personality'] + kinds['relationship'],
                both_history=int(bool(kinds['memory'] and kinds['association'])),
                sha256=sha256(payload.encode()).hexdigest())


def summarize(rows):
    return {k: sum(r[k] for r in rows) for k in rows[0] if k != 'sha256'}


def compare():
    count, tokenizer = train_counter()
    results = {}
    errors = Counter()
    decisions = {b: Counter(false_fit=0, false_reject=0) for b in BUDGETS}
    cases_seen = 0
    for case in cases():
        cases_seen += 1
        text, groups = packet_from(case, count)
        actual = {b: run_case(case, arm, count)[0]['sha256'] for b, arm in
                  [(64, 'small'), (128, 'tight'), (512, 'full')]}
        family = case[1]
        base = count(serialize(text, []))
        deltas = [count(serialize(text, [g])) - base for g in groups]
        for mask in range(1 << len(groups)):
            selected = [i for i in range(len(groups)) if mask & (1 << i)]
            additive = base + sum(deltas[i] for i in selected)
            exact = count(serialize(text, [groups[i] for i in selected]))
            errors[additive - exact] += 1
            for b in BUDGETS:
                decisions[b]['false_fit'] += int(additive <= b < exact)
                decisions[b]['false_reject'] += int(exact <= b < additive)
        for budget in BUDGETS:
            for arm in ARMS:
                start = perf_counter_ns()
                metrics = replay(text, groups, count, budget, arm)
                elapsed = (perf_counter_ns() - start) / 1e6
                if arm == 'ordered' and budget in actual:
                    if metrics['sha256'] != actual[budget]:
                        raise RuntimeError(f'published request mismatch {case[0]} {budget}')
                results.setdefault(budget, {}).setdefault(arm, []).append((family, metrics, elapsed))
    data = {}
    for budget, arms in results.items():
        data[budget] = {}
        for arm, entries in arms.items():
            times = sorted(t for _, _, t in entries)
            rows = [x for _, x, _ in entries]
            totals = summarize(rows)
            omitted = {f: summarize([x for fam, x, _ in entries if fam != f]) for f in {'theme','instrument','control'}}
            perf = {f'p{q}_ms': times[ceil(q * len(times) / 100) - 1] for q in (50,95,99)}
            data[budget][arm] = dict(totals=totals, omit=omitted, timings=perf, rows=rows)
    return dict(data=data, tokenizer=tokenizer, generation_calls=0,
                ordered_request_checks=3 * cases_seen, additive_minus_exact=dict(errors),
                budget_disagreements=decisions, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = compare()
    args.out.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    print(report['max_rss_kib'], report['tokenizer']['sha256'], report['ordered_request_checks'])
    print(report['additive_minus_exact'], report['budget_disagreements'])
    for budget, results in report['data'].items():
        for arm, result in results.items():
            if arm == 'ordered' and budget == BUDGETS[0]:
                print('budget arm', *result['totals'], 'p50 p95 p99')
            print(budget, arm, *result['totals'].values(), *(round(t,3) for t in result['timings'].values()))
