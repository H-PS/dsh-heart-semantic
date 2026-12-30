"""Compare exact segment-level decision losses on train-family folds and dev only."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from math import exp, fsum
from pathlib import Path
from time import process_time_ns
from unittest.mock import patch

from s90_lanes.eval.api import score_all
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.predicate import competition, segments
from s90_lanes.predicate.api import predict_candidates
from s90_lanes.ranking import coefficients
from scripts.research_frame_v3 import datasets, manifest, peak_rss_kib, summarize
from scripts.research_segments11 import examples, train

ROOT = Path(__file__).resolve().parents[1]
ARMS = [('base', 'conserve')] + [(loss, policy)
        for policy in ('path', 'union', 'anchor', 'empty', 'agree', 'backoff') for loss in ('map', 'exact', 'hamming', 'set_f1')]


def expected(paths, weights, loss):
    """Return utilities on the same feasible path set. Zero-vs-zero F1 is one."""
    if () not in paths or len(paths) > 256:
        raise ValueError('missing null path or unbounded lattice')
    scores = {p: fsum(x * weights.get(k, 0.) for k, x in vec.items()) for p, vec in paths.items()}
    offset = max(scores.values())
    mass = {p: exp(s - offset) for p, s in scores.items()}
    z = fsum(mass.values())
    posterior = {p: m / z for p, m in mass.items()}
    if loss == 'exact':
        return posterior
    # Marginalize jointly by span and true set size, retaining size correlations.
    joint = defaultdict(Counter)
    for path, prob in posterior.items():
        for i in path:
            joint[i][len(path)] += prob
    if loss == 'hamming':
        # E[-|pred XOR true|] plus the same constant E[|true|] for all paths.
        return {path: fsum(2 * fsum(joint[i].values()) - 1 for i in path) for path in paths}
    if loss != 'set_f1':
        raise ValueError('unknown loss')
    return {p: fsum(2 * mass / (len(p) + n) for i in p for n, mass in joint[i].items())
            if p else posterior[()] for p in paths}


def decision(paths, weights, *, loss):
    utilities = expected(paths, weights, loss)
    best = max(utilities, key=utilities.get)
    # A bounded exclusion margin, not a calibrated probability. For Hamming,
    # dropping i from any feasible path costs at most one unit of utility.
    return {i: .5 + .5 * min(1., utilities[best] - max(v for p, v in utilities.items() if i not in p))
            for i in best}


def splits(rows):
    from sklearn.model_selection import GroupKFold
    families = [r['family'] for r in rows]
    for fit, test in GroupKFold(n_splits=5).split(rows, groups=families):
        if {families[i] for i in fit} & {families[i] for i in test}:
            raise ValueError('training family overlap')
        yield [rows[i] for i in fit], [rows[i] for i in test]


def classify(turns, pool, *, reference, model, loss, policy):
    original = list(competition.compete(turns, pool, reference))
    if loss == 'base':
        return original
    decide = segments.decide if loss == 'map' else partial(decision, loss=loss)
    with patch.object(segments, 'decide', decide):
        changed = segments.rerank(turns, pool, original, model, policy=policy)
    if [x['span'] for x in changed] != [x['span'] for x in pool]:
        raise ValueError('proposal pool drift')
    return changed


def active(result):
    return {tuple(c['span']) for c in result if 'fusion:alternative' not in c['evidence']}


def train_oof(training):
    """Only predicate decisions, before joint rejection. Refit both train-dependent heads."""
    report = defaultdict(Counter)
    folds = []
    for fit, test in splits(training):
        model = train(examples(fit))
        reference = competition.train(fit)
        folds.append(dict(samples=len(test), families=len({r['family'] for r in test})))
        for turns, pool, gold in examples(test):
            baseline = None
            for loss, policy in ARMS:
                out = classify(turns, pool, reference=reference, model=model, loss=loss, policy=policy)
                chosen = active(out)
                if baseline is None:
                    baseline = chosen
                report[loss + '_' + policy].update(new_tp=len((chosen - baseline) & gold),
                                                  new_fp=len((chosen - baseline) - gold),
                                                  lost_tp=len((baseline - chosen) & gold))
                report[loss + '_' + policy].update(gold=len(gold), hit=len(gold & chosen), pred=len(chosen),
                                                   negatives=int(not gold), false_alarm=int(not gold and bool(chosen)))
    for counts in report.values():
        counts['f1'] = round(2 * counts['hit'] / (counts['pred'] + counts['gold']), 6)
    return dict(folds=folds, arms=report)


def changes(rows, original, altered):
    stats = Counter()
    for row, before, after in zip(rows, original, altered, strict=True):
        gold = {tuple(e['predicate']) for e in row['gold']['events']}
        base, now = ({tuple(e['predicate']) for e in output['events']} for output in (before, after))
        for i, a, b in now - base:
            key = 'replacement' if any(j == i and c < b and d > a for j, c, d in base) else 'new'
            stats[key + ('_tp' if (i, a, b) in gold else '_fp')] += 1
        stats.update(lost_tp=len((base - now) & gold), removed_fp=len((base - now) - gold))
    return stats


def run_dev(rows, model, reference):
    report = {}
    baseline = family = None
    for loss, policy in ARMS:
        times, results = [], []

        def predict(turns):
            return classify(turns, predict_candidates(turns), reference=reference, model=model,
                            loss=loss, policy=policy)

        with (patch('s90_lanes.predicate.api.predict_engine_candidates', predict),
              patch('s90_lanes.predicate.api.SEGMENT_DECODER', None if loss == 'base' else loss + '_' + policy,
                    create=True)):
            for row in rows:
                start = process_time_ns()
                out = analyze_dialogue(row['turns'], {'mode': 'candidate'})
                times.append(process_time_ns() - start)
                diag = out['diagnostics']
                if (diag['errors'] or diag['missing_modules'] or diag['input_mutations']
                        or diag['selected'] != 'candidate' or diag['role_decoder'] != 'rank:role-v3'
                        or any(diag['stages'].get(k) != 'RUN' for k in ('predicate','argument','crossturn','joint'))):
                    raise RuntimeError('unexpected candidate route')
                results.append(out)
        metrics, fam = summarize(rows, results, times, family)
        if baseline is None:
            baseline, family = results, fam
        metrics['delta'] = changes(rows, baseline, results)
        metrics['predicate_f1'] = score_all(rows, results)['predicate_f1']
        metrics['cpu_dialogues_s'] = round(len(rows) * 1e9 / sum(times), 2)
        report[loss + '_' + policy] = metrics
    return report


def ids():
    inputs = manifest()
    for path in ('scripts/research_segments11.py','s90_lanes/predicate/segments.py','scripts/research_path14.py'):
        inputs[path] = sha256((ROOT/path).read_bytes()).hexdigest()
    return inputs


def compare():
    before = ids()
    training, dev = datasets()
    start = process_time_ns()
    oof = train_oof(training)
    oof_ms = round((process_time_ns() - start) / 1e6, 2)
    reference = competition.train(training)
    if reference != coefficients('competition'):
        raise RuntimeError('competition baseline no longer reproducible')
    start = process_time_ns()
    model = train(examples(training))
    fit_ms = round((process_time_ns() - start) / 1e6, 2)
    if (ROOT / 's90_lanes/segments.json').exists() and model != coefficients('segments'):
        raise RuntimeError('different segment weights')
    results = run_dev(dev, model, reference)
    if before != ids():
        raise RuntimeError('input drift during experiment')
    return dict(inputs=before, train_oof_before_joint=oof, dev=results, peak_rss_kib=peak_rss_kib(),
                oof_ms=oof_ms, fit_ms=fit_ms, extra_generative_calls=0,
                segment_sha256=sha256(json.dumps(model, sort_keys=True, ensure_ascii=False).encode()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(compare(), ensure_ascii=False, sort_keys=True, indent=2))
