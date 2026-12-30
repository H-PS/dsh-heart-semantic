"""Train/dev-only independent replay of SELECT46 base and two-way drop/add."""
import argparse
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from unittest.mock import patch

from s90_integrated import decoder
from s90_integrated.schema import utf16_offsets
from s90_lanes.eval.dataset import read_rows
from s90_lanes.predicate import api, segments
from s90_lanes.ranking import coefficients
from scripts import recount_selector45 as independent
from scripts.recount_selector45 import FLAGS, ROOT, digest, ratio


REPORT = ROOT / 'SELECT46-consensus-dev.json'
REPORT_SHA = '268be9102c192b9c39e58b541665641bd30bcdb80a3a4abafd010aa4cf6f8597'
ARMS = ('base', 'ta_drop_add')
ALT = 'fusion:alternative'
EVENT_KEYS = ('predicate', 'status', 'factuality', 'source', 'source_span', 'memory_eligible',
              *FLAGS, 'unresolved')


def fit(rows, snapshot):
    from scripts.research_segments11 import examples, train
    from scripts.selector44 import TARGET, normalize, sources
    from scripts.study_bio29 import check_partition

    inputs = sources()
    masked = [normalize(row, TARGET, index) for index, row in enumerate(rows)]
    checks = {domain: check_partition(batch, masked) for domain, batch in inputs.items()}
    if checks != snapshot['checks']:
        raise ValueError('partition mismatch')
    inventory = {key: dict(rows=len(batch), sha256=digest(batch)) for key, batch in inputs.items()}
    auxiliary = [row for key in ('seed', 'argument', 'external') for row in inputs[key]]
    models, fits = [], {}
    for key, batch in [('t', inputs[TARGET]), ('a', auxiliary)]:
        model = train(list(examples(batch)))
        size = len(json.dumps(model, ensure_ascii=False, sort_keys=True).encode())
        fits[key] = dict(dialogues=len(batch), sha256=digest(model), bytes=size)
        if any(snapshot['fits'][key][field] != value for field, value in fits[key].items()):
            raise ValueError('retrained model mismatch: ' + key)
        if not (model['prior'] and model['structure']) or (key == 't' and model != coefficients('segments')):
            raise ValueError('segment configuration drift')
        models.append(model['weights'])
    return models, dict(inventory=inventory, fits=fits, checks=checks)


def choose(paths, original, target, auxiliary):
    """Use feasible path membership, not the study's overlap or revision code."""
    feasible = {frozenset(path) for path in paths}
    if any(choice not in feasible for choice in (original, target, auxiliary)):
        raise ValueError('invalid input path')
    if not original or not target or not auxiliary:
        return original
    union = target | auxiliary
    if union < original:
        return union
    winner = original | {item for item in target & auxiliary if original | {item} in feasible}
    if winner not in feasible:
        raise ValueError('invalid consensus')
    return winner


def consensus(turns, *, models, operations):
    pool, ranked = api._ranked_pool(turns)
    if any((item['span'], item['kind']) != (old['span'], old['kind'])
           for item, old in zip(pool, ranked, strict=True)):
        raise ValueError('candidate alignment mismatch')
    result = list(ranked)
    operations.update(interventions=1)
    covered = set()
    for members, paths in segments.lattice(turns, pool):
        if covered.intersection(members) or len(members) > 8 or len(paths) > 256 or () not in paths:
            raise ValueError('invalid lattice')
        covered.update(members)
        original = {index for index in members if ALT not in ranked[index]['evidence']}
        operations.update(clauses=1, active=len(original), empty=int(not original))
        if not original:
            continue
        first, second = [segments.decide(paths, weights) for weights in models]
        selected = choose(paths, original, set(first), set(second))
        operations.update(votes=2, abstentions=int(not first or not second), changes=int(selected != original),
                          promoted=len(selected - original), demoted=len(original - selected))
        for index in original ^ selected:
            prior = ranked[index]
            if index in original:
                evidence = [*prior['evidence'], ALT, 'study46:drop']
                score = min(.45, prior['score'])
            else:
                evidence = [tag for tag in prior['evidence'] if tag != ALT] + ['study46:promote']
                score = round(min(first[index], second[index]), 6)
            result[index] = dict(prior, score=score, evidence=evidence)
    if covered != set(range(len(pool))):
        raise ValueError('incomplete lattice; not a valid study case')
    return result


def signature(outputs):
    records = []
    for output in outputs:
        events = [{field: event.get(field) for field in EVENT_KEYS} for event in output['events']]
        roles = sorted([item['predicate'], item['role'], item['span']] for item in output['triples'])
        candidates = [[item['predicate'], ALT in item['evidence']] for item in output['candidates']]
        records.append(dict(events=events, roles=roles, candidates=candidates))
    return digest(records)


def verify(summary, published):
    independent.compare(summary, published)
    counts = summary['counts']
    paired = {field: counts['role_' + field] for field in ('added_fp', 'removed_fp', 'gained', 'lost')}
    for key, actual in dict(signature=summary['signature'], paired_roles=paired,
                            operations=summary['operations'], extra_argument_probes=0).items():
        if published[key] != actual:
            raise ValueError('mismatch: ' + key)
    for prefix in ('role', 'historical_role'):
        misses = sum(counts[prefix + '_' + reason] for reason in independent.MISSES)
        if misses != counts[prefix + '_gold'] - counts[prefix + '_hit']:
            raise ValueError('miss accounting mismatch')


def risk(events, output):
    """Attribute errors include absent predicates. Eligibility is not a memory write."""
    truth = {tuple(event['predicate']): event for event in events}
    found = {tuple(event['predicate']): event for event in output}
    result = Counter(eligible_extra_predicate=0, eligible_wrong_on_gold=0)
    for anchor, gold in truth.items():
        current = found.get(anchor, {})
        flags = {flag for flag in FLAGS if gold[flag]}
        fact = current.get('factuality', current.get('status'))
        exact = fact == gold['factuality'] and current.get('source') == gold['source']
        exact &= all(current.get(key) is gold[key] for key in FLAGS)
        if 'source_span' in gold:
            exact &= current.get('source_span') == gold['source_span']
        result.update(matched=int(bool(current)), factuality_correct=int(fact == gold['factuality']),
                      status_correct=int(current.get('status') == gold['factuality']),
                      status_disagrees=int(bool(current) and current.get('status') != fact),
                      memory_correct=int(current.get('memory_eligible') is gold['memory_eligible']),
                      nonasserted_as_asserted=int(gold['factuality'] != 'asserted' and fact == 'asserted'))
        if flags:
            result.update(flagged=1, flagged_matched=int(bool(current)), flagged_exact=int(exact),
                          flagged_as_asserted=int(fact == 'asserted'),
                          flagged_as_eligible=int(current.get('memory_eligible') is True))
    for anchor, event in found.items():
        if event.get('memory_eligible') is True and not truth.get(anchor, {}).get('memory_eligible'):
            result['eligible_extra_predicate' if anchor not in truth else 'eligible_wrong_on_gold'] += 1
    return result


def breakdown(rows, outputs, baseline):
    families = defaultdict(Counter)
    attributes, history_errors, regressions = Counter(), Counter(), {}
    for row in rows:
        key = row['id']
        current, prior = outputs[key], baseline[key]
        counts = independent.score_pair(row, current, prior)
        group = families[row['family']]
        for field in ('dialogues', 'role_gold', 'role_predicted', 'role_hit', 'role_gained', 'role_lost',
                      'strict_gained', 'strict_lost', 'turns_lost', 'turns_recovered', 'oracle'):
            group[field] += counts[field]
        events = row['gold']['events']
        safety = risk(events, current['events'])
        attributes.update(safety)
        expected = independent.sets(independent.frames(events, gold=True))
        actual = independent.sets(independent.frames(current['events']))
        for anchor, label, span in actual['historical_role'] - expected['historical_role']:
            candidates = [ref for pred, role, ref in expected['role'] if pred == anchor and role == label]
            if anchor not in expected['predicate']:
                reason = 'spurious_predicate'
            elif not candidates:
                reason = 'spurious_role'
            elif candidates[0][0] == anchor[0]:
                reason = 'should_be_local'
            else:
                reason = 'wrong_turn' if candidates[0][0] != span[0] else 'wrong_span'
            history_errors[reason] += 1
        losses = {field: counts[field] for field in ('role_lost', 'role_added_fp', 'historical_role_added_fp',
                  'strict_lost', 'turns_lost', 'predicate_lost') if counts[field]}
        old_roles = independent.sets(independent.frames(prior['events']))['role']
        new_fp = actual['role'] - old_roles - expected['role']
        if new_fp:
            losses['new_fp_spans'] = sorted(new_fp)
        pools = [independent.triples(item['argument_candidates'], row['turns'],
                 {tuple(candidate['predicate']) for candidate in item['candidates']}) for item in (prior, current)]
        lost = (pools[0] - pools[1]) & expected['role']
        if lost:
            losses['lost_oracle'] = len(lost)
            losses['lost_oracle_spans'] = sorted(lost)
        if losses:
            regressions[key] = losses
    for group in families.values():
        group['role_f1'] = ratio(2 * group['role_hit'], group['role_gold'] + group['role_predicted'])
    return dict(by_family=families, risk=attributes, history_false_positives=history_errors,
                local_regressions=regressions)


def replay(rows, models):
    operations = Counter()
    original = api.predict_engine_candidates
    candidate = partial(consensus, models=models, operations=operations)
    with patch.object(decoder, 'decode_dialogue', side_effect=AssertionError('fallback forbidden')) as fallback:
        baseline = independent.infer(rows, original)
        revised = independent.infer(rows, candidate)
        if api.predict_engine_candidates is not original or independent.infer(rows, original) != baseline:
            raise ValueError('selector rollback mismatch')
        fallback.assert_not_called()
    if operations['interventions'] != len(rows):
        raise ValueError('missing or repeated intervention')
    return baseline, revised, dict(operations)


def audit_dev(rows, models, snapshot):
    base, revised, operations = replay(rows, models)
    arms = {}
    for name, outputs in zip(ARMS, (base, revised), strict=True):
        if {out['engine_version'] for out in outputs.values()} != {snapshot['engine']}:
            raise ValueError('engine drift')
        summary = independent.recount(rows, outputs, base)
        summary.update(signature=signature(outputs[row['id']] for row in rows),
                       operations=operations if name != 'base' else {})
        verify(summary, snapshot['arms'][name])
        summary.update(breakdown(rows, outputs, base))
        counts = summary['counts']
        errors = counts['historical_role_predicted'] - counts['historical_role_hit']
        if sum(summary['history_false_positives'].values()) != errors:
            raise ValueError('history FP accounting mismatch')
        arms[name] = summary
    return dict(arms=arms, raw_pool_sha256=digest({key: output['raw_sha256'] for key, output in base.items()}),
                lengths=Counter(len(row['turns']) for row in rows), calls=3 * len(rows),
                negative_families=len({row['family'] for row in rows if not row['gold']['events']}),
                rollback_identical=len(rows), fallback_calls=0)


def main():
    payload = REPORT.read_bytes()
    if sha256(payload).hexdigest() != REPORT_SHA:
        raise ValueError('SELECT46 snapshot changed')
    snapshot = json.loads(payload)
    rows = read_rows('dev')
    if (digest(rows) != independent.DEV or snapshot['split'] != 'dev' or snapshot['dev_dialogues'] != len(rows)
            or snapshot['calls'] != len(rows) * len(snapshot['arms']) or snapshot['generated'] != 0):
        raise ValueError('dev or run metadata mismatch')
    models, training = fit(rows, snapshot)
    return dict(report_sha256=REPORT_SHA, dev_sha256=digest(rows), engine=snapshot['engine'],
                development_only=True, generated=0, training=training, dev=audit_dev(rows, models, snapshot))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    output = json.dumps(main(), ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + '\n'
    if args.save:
        (ROOT / 'SELECT46-AUDIT.json').write_text(output, encoding='utf-8')
    else:
        print(output, end='')
