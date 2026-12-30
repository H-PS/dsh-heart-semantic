"""Train/dev only. Run with python -B -m scripts.study_bio29 after scripts.research25."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
from pathlib import Path
import re
from time import process_time_ns
from unicodedata import normalize

from s90_integrated.schema import ROLES
from s90_lanes.eval.dataset import fingerprints
from s90_lanes.predicate.data import gold_spans
from scripts import research25 as r
from scripts.research_frame_v3 import manifest, verify_inputs

STUDIES = ('reference', 'typed', 'independent', 'exact', 'contained', 'clause', 'consensus')
BOUNDARY = re.compile(r'[，。？！；：、…,.?!;:\r\n]')


def check_partition(fit, held):
    """Check IDs, available family metadata, normalized dialogues and masked frames."""
    def keys(rows):
        if not rows or len({x['id'] for x in rows}) != len(rows):
            raise ValueError('empty partition or duplicate ID')
        return {key for x in rows for key in
                [('id', x['id']), *([('family', x['family'])] if 'family' in x else []),
                 *fingerprints(x)]}

    if keys(fit) & keys(held):
        raise ValueError('study partition overlap')

    def phrases(rows):
        return {re.sub(r'\W', '', normalize('NFKC', turn['text']).casefold())
                for row in rows for turn in row['turns']} - {''}

    common = phrases(fit) & phrases(held)
    return dict(shared_turns=len(common), longest_shared=max(map(len, common), default=0))


def audit(train, dev):
    """The predicate seed has no argument labels. Compare like-for-like masks."""
    rows = train + dev
    auxiliary = r.slots.check_auxiliary(rows)
    arguments = r.slots.load('train')
    for row in arguments:
        for event in row['gold']['events']:
            event['roles'] = {a['role']: a['span'] for a in event['arguments']}
    seeds = r.api.load_split('train')
    predicates = []
    for row in seeds:
        offsets = [r.utf16_offsets(t['text']) for t in row['turns']]
        events = [dict(predicate=[t, offsets[t][a], offsets[t][b]], roles={})
                  for t, a, b in gold_spans(row)]
        predicates.append(dict(row, gold=dict(events=events)))
    checks = dict(train_dev=check_partition(train, dev))
    for name, split in [('train', train), ('dev', dev)]:
        masked = [dict(x, gold=dict(events=[dict(e, roles={}) for e in x['gold']['events']]))
                  for x in split]
        checks['predicate_' + name] = check_partition(predicates, masked)
        checks['argument_' + name] = check_partition(arguments, split)
    return dict(argument_train=auxiliary, predicate_train=len(predicates), checks=checks,
                argument_families_available=all('family' in x for x in arguments),
                folds=[check_partition(fit, held) for fit, held in r.checked_splits(train)])


def cuts(turns, active, decoded, policy):
    """Return a predicate -> (argument role, argument span) mapping before joint."""
    if policy not in STUDIES[1:]:
        raise ValueError('unknown veto policy')
    active = {tuple(r.validate_span(s, turns)) for s in active}
    decoded = [(role, tuple(r.validate_span(s, turns)), score) for role, s, score in decoded]
    end = defaultdict(int)
    for role, (t, a, b), _ in sorted(decoded, key=lambda item: item[1]):
        if role != 'P' and role not in ROLES:
            raise ValueError('unknown BIO role')
        if a < end[t]:
            raise ValueError('overlapping BIO spans')
        end[t] = b
    agreement = {s for role, s, _ in decoded if role == 'P' and s in active}

    def same_clause(span, anchor):
        if span[0] != anchor[0]:
            return False
        if policy != 'clause':
            return True
        lo, hi = min(span[1], anchor[1]), max(span[2], anchor[2])
        raw = turns[span[0]]['text'].encode('utf-16-le')
        return not BOUNDARY.search(raw[2 * lo:2 * hi].decode('utf-16-le'))
    result = {}
    for role, arg, _ in decoded:
        if role == 'P' or not any(same_clause(arg, s) for s in agreement):
            continue
        for span in active:
            if not (span[0] == arg[0] and arg[1] <= span[1] and span[2] <= arg[2]):
                continue
            if (policy == 'exact' and span != arg) or (policy == 'contained' and span == arg):
                continue
            result[span] = (role, arg)
    return result


def select(turns, *, models, competition, segment, arm, trace):
    if arm not in STUDIES:
        raise ValueError('unknown study arm')
    pool = r.api.predict_candidates(turns)
    prior = list(r.competition.compete(turns, pool, competition))
    original = r.segments.rerank(turns, pool, prior, segment, policy='empty')
    if arm == 'reference':
        trace.append({})
        return original
    def veto(name):
        return cuts(turns, r.active(original), r.decode(turns, pool, models[name]), arm)
    excluded = veto('independent' if arm == 'independent' else 'typed')
    if arm == 'consensus':
        other = veto('independent')
        excluded = {p: pair for p, pair in excluded.items() if p in other}
    trace.append(excluded)
    return [dict(c, score=min(c['score'], .45), evidence=[*c['evidence'], r.ALT])
            if tuple(c['span']) in excluded else c for c in original]


def analyze(rows, runs, decisions):
    summary = r.stats(rows, runs)
    for arm, (predictions, _) in runs.items():
        counts, losses, by_role = Counter(), Counter(), Counter()
        for row, before, after, cut in zip(rows, runs['reference'][0], predictions,
                                           decisions[arm], strict=True):
            gold = {tuple(e['predicate']) for e in row['gold']['events']}
            prev, now = ({tuple(e['predicate']) for e in d['events']} for d in (before, after))
            for pred, (role, arg) in cut.items():
                relation = 'equal' if arg == pred else 'contained'
                by_role[role] += 1
                counts[relation] += 1
                if pred in gold:
                    counts['gold_' + relation] += 1
                if pred in gold & (prev - now):
                    losses[(row['family'], role, relation)] += 1
            counts['indirect_loss'] += len((gold & (prev - now)) - set(cut))
        summary[arm]['veto'] = dict(counts=counts, by_role=by_role,
            lost_predicates=[dict(family=k[0], argument=k[1], relation=k[2], count=v)
                             for k, v in sorted(losses.items())])
    return summary


def evaluate(folds, *, dev=False):
    order = []
    runs = defaultdict(lambda: ([], []))
    decisions = defaultdict(list)
    for fit, held in folds:
        check_partition(fit, held)
        if dev and (fit, held) != r.datasets():
            raise ValueError('installed heads require the complete train/dev split')
        order.extend(held)
        competition = r.coefficients('competition') if dev else r.competition.train(fit)
        segment = r.coefficients('segments') if dev else r.slots.train(r.slots.examples(fit))
        base = partial(r.slots.routed, reference=competition, model=segment)
        weights = r.coefficients('role_rank') if dev else r.slots.train_heads(fit, base)['binary_binary']
        samples = [(row, list(r.features(row['turns'], r.api.predict_candidates(row['turns']))))
                   for row in fit]
        models = {mode: r.fit(samples, mode) for mode in ('typed', 'independent')}
        for arm in STUDIES:
            predictor = partial(select, models=models, competition=competition,
                                segment=segment, arm=arm, trace=decisions[arm])
            results, times = r.slots.evaluate(held, predictor, weights)
            runs[arm][0].extend(results)
            runs[arm][1].extend(times)
    return analyze(order, runs, decisions)


def compare():
    started = process_time_ns()
    before = r.inputs()
    frozen = manifest()
    verify_inputs(frozen)
    script = sha256(Path(__file__).read_bytes()).hexdigest()
    train, dev = r.datasets()
    isolation = audit(train, dev)
    result = dict(oof=evaluate(r.checked_splits(train)), dev=evaluate([(train, dev)], dev=True))
    verify_inputs(frozen)
    if before != r.inputs() or script != sha256(Path(__file__).read_bytes()).hexdigest():
        raise RuntimeError('input drift')
    return dict(**result, inputs=before, script=script, isolation=isolation,
                peak_rss_kib=r.peak_rss_kib(), cpu_ms=round((process_time_ns() - started) / 1e6, 2),
                extra_generative_calls=0)


if __name__ == '__main__':
    print(r.encoded(compare()).decode(), end='')
