"""Reproduce the S87/S88 fixture-only audit with the original decoders."""

import json

from evaluate import R, key, load
from core import build_slot_candidates, propose_recovery_predicates
from rerank import Model, normalize_base_row, predict_dialogue
from joint88.run import JointModel, load_dependencies, process_dialogue
from mention88.mentions import augment


def audit():
    directory = R / 'fixtures'
    weights = directory / 'demo-model.json'
    deps = load_dependencies()
    old, new = Model.load(weights), JointModel.load(weights)
    rows = [load(directory / f'{name}.jsonl') for name in ('input', 'base', 'gold')]
    report = {'fixture_only': True, 'gold_predicates': 0, 'recovery_pool_hits': 0}
    for name, decode in [('S87', lambda: predict_dialogue(turns, base, old, enable_recovery=False)),
                         ('S88', lambda: process_dialogue(turns, base, deps, new))]:
        stats = dict(tp=0, fp=0, fn=0, history_tp=0, history_fp=0, history_fn=0,
                     same_span=0, missed_predicates=[], extra_predicates=[],
                     oracle_history_misses=[], history_unreachable=[], history_ranking_misses=[])
        for number, (row, upstream, gold) in enumerate(zip(*rows, strict=True), 1):
            turns = row['turns']
            base = normalize_base_row(upstream, turns)
            output, _ = decode()
            truth = {key(item) for item in gold['triples']}
            predicted = {key(item) for item in output}
            gold_preds = {item[0] for item in truth}
            actual = {item[0] for item in predicted}
            if name == 'S87':
                proposals = {tuple(item['predicate']) for item in propose_recovery_predicates(turns, len(turns) - 1)}
                report['gold_predicates'] += len(gold_preds)
                report['recovery_pool_hits'] += len(proposals & gold_preds)
            stats['missed_predicates'].extend([number] * len(gold_preds - actual))
            stats['extra_predicates'].extend([number] * len(actual - gold_preds))
            stats['same_span'] += len(predicted) - len({(pred, span) for pred, role, span in predicted})
            for field, group in [('tp', truth & predicted), ('fp', predicted - truth), ('fn', truth - predicted)]:
                stats[field] += len(group)
                stats['history_' + field] += sum(span[0] < pred[0] for pred, role, span in group)
            for pred, role, span in sorted(truth):
                if pred[0] == span[0]:
                    continue
                pool = build_slot_candidates(turns, base, list(pred), role)
                if name == 'S88':
                    pool = augment(turns, base, list(pred), role, pool)
                covered = any(tuple(item['cand']['span']) == span for item in pool)
                if not covered:
                    stats['oracle_history_misses'].append([number, role])
                if pred not in actual:
                    stats['history_unreachable'].append([number, role])
                elif covered and (pred, role, span) not in predicted:
                    stats['history_ranking_misses'].append([number, role])
        report[name] = stats
    return report


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
