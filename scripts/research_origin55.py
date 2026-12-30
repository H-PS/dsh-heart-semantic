"""CPU-only source-boundary ablation. Run serially on train/dev, never write model files."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time_ns
from unittest.mock import patch

from scripts import history51_support as support
from scripts.history51_support import old, prior
from s90_lanes.argument import link
from s90_lanes.argument.spans import BODY, EXIST, PUNCT, TIME, THIRD, animate
from s90_lanes.eval.api import score_all

REFERENCE = 'e7cb1bfd24ce643417b15f3be3415406681e4b723fb6a29e5cd55b50e370a436'
ARMS = ('guard', 'reserve', 'shared', 'valency')
SOURCE = 'origin55:localizer'
SHARED = 'origin55:shared-theme'
PREVIEW = link.select_links


def heads(turns, candidates, base):
    """Only one unambiguous local source frame per turn, with distinct object and head.

    Ref idea: https://universaldependencies.org/zh/dep/case-loc.html
    """
    raw = [t['text'].encode('utf-16-le') for t in turns]

    def read(s):
        i, l, r = s
        return raw[i][2*l:2*r].decode('utf-16-le')

    events = {tuple(c['span']): c for c in candidates if EXIST.fullmatch(read(c['span']))}
    lefts, objects = defaultdict(set), defaultdict(dict)
    for item in base:
        p, role, s = old.key(item)
        if p not in events or s[0] != p[0]:
            continue
        if s[1] >= p[2] and role == 'theme' and item['confidence'] > .5:
            if not PUNCT.search(read((p[0], p[2], s[2]))):
                objects[p][s] = item['confidence']
        if role not in ('theme', 'actor', 'location') or s[2] > p[1]:
            continue
        if PUNCT.search(read((s[0], s[1], p[1]))):
            continue
        word = read(s)
        if len(word) <= 1 or word[-1] not in '里内外上下':
            continue
        head = word[:-1]
        if (not head.strip() or TIME.search(head) or head in THIRD or animate(head) or BODY.search(head)
                or re.search(r'[我你他她它]|自己|本人', head)):
            continue
        # All accepted postpositions here are single BMP code points.
        lefts[p].add((s[0], s[1], s[2]-1))
    grouped = defaultdict(dict)
    for p, locations in lefts.items():
        if len(locations) == len(objects[p]) == 1:
            loc, = locations
            theme, = objects[p]
            grouped[p[0]][loc, theme] = p, objects[p][theme]
    return {i: next(iter(options.items())) for i, options in grouped.items() if len(options) == 1}


def reserve(candidates, base, mode, *, pairs, source_fn):
    """Replace at most the weakest source. Never widen the source cap."""
    bank = source_fn(candidates, base, mode)
    index = {tuple(c['span']): c for c in candidates}
    for i, ((loc, _), (p, score)) in pairs.items():
        values = bank.setdefault(i, [])
        if not any((r, s) == ('location', loc) for _, r, s in values):
            c = index[p]
            values[old.PER_TURN-1:] = [((score, int('fusion:alternative' not in c['evidence']),
                                        c['score']), 'location', loc)]
        if len(values) > old.PER_TURN:
            raise ValueError('source cap exceeded')
    return bank


def strategy(turns, candidates, arguments, context, *, arm, weights, **kwargs):
    if arm not in ARMS[1:]:
        raise ValueError('unknown ablation')
    base = old.REFINE(turns, candidates, arguments, context, **kwargs)
    pairs = heads(turns, candidates, base)
    source = partial(reserve, pairs=pairs, source_fn=old.sources)
    # The prior path always obtains base before invoking the source function.
    with patch.object(old, 'sources', source), patch.object(old, 'REFINE', lambda *a, **k: base):
        out = prior.extend(turns, candidates, arguments, context, weights=weights, **kwargs)
    if not pairs:
        return out
    by_p = defaultdict(list)
    derived = []
    for item in out:
        p, role, s = old.key(item)
        if (role == 'location' and prior.MARK in item['evidence'] and s[0] in pairs
                and s == pairs[s[0]][0][0]):
            item['evidence'].append(SOURCE)
            # No empirical training support for the new relation. Keep diagnostic only.
            item['confidence'] = 0.
            derived.append(item)
        else:
            by_p[p].append(item)
    if arm == 'reserve':
        return out
    for item in derived:
        p, _, s = old.key(item)
        (_, theme), (_, strength) = pairs[s[0]]
        text = turns[p[0]]['text']
        predicate = text.encode('utf-16-le')[2*p[1]:2*p[2]].decode('utf-16-le')
        if arm == 'valency' and not EXIST.fullmatch(predicate):
            continue
        if p[0] != s[0]+1 or link._REPORTED.search(text) or any(
                a['role'] == 'location' for a in by_p[p]):
            continue
        selected, _, _ = PREVIEW(dict(predicate=list(p)), by_p[p])
        for other in selected:
            if other['role'] == 'theme' and tuple(other['span']) == theme:
                item['evidence'].append(SHARED)
                item['confidence'] = min(strength, other['confidence'])
    return out


def eligible(out):
    """A writable predicate must not acquire a new argument or attribution."""
    return {tuple(e['predicate']): (e['source'], e['factuality'], e['status'], e['unresolved'],
                                    frozenset((a['role'], tuple(a['span'])) for a in e['arguments']))
            for e in out['events'] if e['memory_eligible']}


def recount(rows, outputs, original):
    counts = Counter()
    changed = set()
    for row in rows:
        expected = old.gold(row)
        out, base = outputs[row['id']], original[row['id']]
        pool = {old.key(x) for x in out['argument_candidates']}
        before = {old.key(x) for x in base['argument_candidates']}
        actual = {old.key(x) for x in out['triples']}
        prior_edges = {old.key(x) for x in base['triples']}
        if len(pool) != len(out['argument_candidates']) or len(actual) != len(out['triples']):
            raise ValueError('duplicate link')
        if not actual <= pool:
            raise ValueError('output outside the pool')
        if max(Counter(k[:2] for k in pool).values(), default=0) > link._LIMIT:
            raise ValueError('slot cap exceeded')
        if actual != prior_edges:
            changed.add(row['family'])
        previous, current = eligible(base), eligible(out)
        if not current.items() <= previous.items():
            raise ValueError('new or changed memory eligibility')
        counts.update(lost_eligibility=len(previous)-len(current))
        counts.update(history_pool=sum(s[0] < p[0] for p, _, s in expected & pool),
                      new_options=len(pool-before), lost_options=len(before-pool),
                      new_gold_options=len(expected & (pool-before)), lost_gold_options=len(expected & (before-pool)),
                      new_true=len(expected & (actual-prior_edges)), new_false=len(actual-prior_edges-expected),
                      lost_true=len(expected & (prior_edges-actual)), lost_false=len(prior_edges-actual-expected),
                      derived=sum(SOURCE in x['evidence'] for x in out['argument_candidates']))
    result = score_all(rows, [outputs[row['id']] for row in rows])
    keys = ('role_f1', 'argument_oracle_coverage', 'historical_role_hit', 'historical_role_predicted',
            'historical_role_recall', 'historical_role_precision', 'strict_complete_event_accuracy',
            'predicate_f1', 'factuality_accuracy', 'negated_f1', 'quoted_f1', 'hypothetical_f1')
    return dict(delta=counts, changed_families=len(changed), signature=old.reference.signature(outputs.values()),
                metrics={k: result[k] for k in keys})


def experiment():
    files = support.inventory()
    reference = (prior.REFERENCE.parent / 'HISTORY52-dev.json').read_bytes()
    if sha256(reference).hexdigest() != REFERENCE or not files.items() <= json.loads(reference)['files'].items():
        raise ValueError('route changed')
    _, train, dev = prior.manifest()
    start = process_time_ns()
    weights = prior.fit_slots(prior.fit_rows(train)['active'], 'root')
    training_ms = round((process_time_ns() - start) / 1e6, 2)
    inputs = [dict(id=r['id'], turns=r['turns']) for r in dev]
    arms = {}
    for arm in ARMS:
        method = partial(prior.extend, weights=weights) if arm == 'guard' else partial(
            strategy, arm=arm, weights=weights)
        with support.guarded(True):
            outputs, cost = old.run(inputs, method)
        if arm == 'guard':
            baseline = outputs
        arms[arm] = recount(dev, outputs, baseline) | cost
    if arms['reserve']['signature'] != arms['guard']['signature']:
        raise ValueError('source replacement changed decisions on dev')
    if (arms['guard']['signature'] != json.loads(reference)['arms']['guard']['signature']
            or files != support.inventory()):
        raise ValueError('guard drift')
    locations = Counter('local' if p[0] == s[0] else 'history'
                        for row in train for p, role, s in old.gold(row) if role == 'location')
    return dict(arms=arms, train=old.audit.digest(train), dev=old.audit.digest(dev),
                reference=REFERENCE, generated=0, calls=len(inputs)*len(arms),
                train_location=dict(local=locations['local'], history=locations['history']),
                training_cpu_ms=training_ms, model=old.audit.digest(weights),
                peak_kib=old.peak_rss_kib(), script=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(experiment(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
