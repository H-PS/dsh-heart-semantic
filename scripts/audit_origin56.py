"""Paired replay of frozen methods on BLIND55. Publish only counts and digests.

Run in a single process. No candidate fitting on the probes, no changes to
the original protocol, and no prior projections served to inference.
"""
from argparse import ArgumentParser
from copy import deepcopy
from functools import partial
from hashlib import sha256
from inspect import getsourcefile
import json
from pathlib import Path
import re
from time import process_time_ns

from scripts import blind55 as protocol, research_origin55 as origin, verify_blind55 as audit
from scripts.blind55 import digest, old, prior, require

ROOT = Path(__file__).resolve().parents[1]
FREEZE = '723bc3d609c4def989ec5897b2d270984126d91cdffe04cd9822157e4debdaba'
PIN = protocol.FOLDER / 'AUDIT56-freeze.json'


def checked(path, expected):
    require(sha256(path.read_bytes()).hexdigest() == expected, 'file drift')


def inventory(extras):
    frozen = audit.read(PIN, FREEZE)
    for name, expected in frozen['files'].items():
        checked(ROOT / name, expected)
    require(protocol.manifest() == audit.read(protocol.PIN, audit.FREEZE), 'BLIND55 inputs')
    require(tuple(frozen['methods']) == origin.ARMS, 'methods')
    extra_files = {}
    for name, (strategy, expected) in extras.items():
        require(re.fullmatch('[a-z][a-z0-9_]*', name) and name not in origin.ARMS, 'duplicate arm')
        target = strategy.func if isinstance(strategy, partial) else strategy
        path = Path(getsourcefile(target)).resolve()
        require(path.parent == ROOT / 'scripts' and re.fullmatch('[a-z][a-z0-9_]*[.]py', path.name),
                'external strategy')
        checked(path, expected)
        params = {}
        if isinstance(strategy, partial):
            require(not strategy.args and 'weights' not in strategy.keywords, 'unexpected strategy binding')
            params = strategy.keywords
        extra_files[name] = dict(file=path.name, sha256=expected, function=target.__name__,
                                 parameters_sha256=digest(params))
    return dict(freeze=FREEZE, source=sha256(Path(__file__).read_bytes()).hexdigest(), extras=extra_files)


def infer(inputs, strategy):
    """The protocol batches anonymous integers and plain speaker/text pairs only."""
    require(all(set(row) == {'id', 'turns'} and type(row['id']) is int and row['id'] == i
                and all(set(t) == {'speaker', 'text'} for t in row['turns'])
                for i, row in enumerate(inputs)), 'unexpected inference field')
    batch = deepcopy(inputs)
    with protocol.study.guarded(True):
        outputs, perf = old.run(batch, strategy)
    require(batch == inputs and list(outputs) == list(range(len(batch))), 'batch changed')
    return outputs, perf


def evidence(outputs):
    """All turns, including those without a gold edge. No accuracy claims on those."""
    result = dict(eligible=set(), pool=set(), emitted=set())
    for i, out in outputs.items():
        for event in out['events']:
            if event['memory_eligible']:
                attributes = {k: event.get(k) for k in (*old.reference.EVENT_KEYS,
                                                         'attribution', 'revision_provenance')}
                roles = [{k: a.get(k) for k in ('role', 'span', 'status', 'unresolved')}
                         for a in event['arguments']]
                result['eligible'].add((i, digest(attributes), tuple(sorted(map(digest, roles)))))
        for key, field in [('pool', 'argument_candidates'), ('emitted', 'triples')]:
            result[key].update((i, old.key(item)) for item in out[field])
    return result


def project(rows, outputs, perf):
    observations = [protocol.project(row, out) for row, out in zip(rows, outputs.values(), strict=True)]
    # The independent verifier checks arrays as they would be stored in JSON.
    arm = dict(**perf, signature=old.reference.signature(outputs.values()),
               metrics=protocol.recount(observations), observations=observations)
    return json.loads(json.dumps(arm, allow_nan=False))


def summary(row_count, guard, candidate, name, fit_ms):
    arms = {'guard': guard}
    if name != 'guard':
        arms['candidate'] = candidate
    label = None if name == 'guard' else name
    report = dict(arms=arms, freeze=audit.FREEZE, guard_fit_cpu_ms=fit_ms,
                  candidate=label, generated=0, peak_kib=old.peak_rss_kib(), calls=len(arms)*row_count)
    paired = audit.verify(report, label)
    return {k: v for k, v in candidate.items() if k != 'observations'} | dict(
        paired=paired, projections_sha256=digest(candidate['observations']))


def experiment(extras=None):
    """extras maps each frozen arm name to (callable, script SHA). Inject weights by keyword."""
    extras = dict(extras or {})
    pins = inventory(extras)
    _, train, _ = prior.manifest()
    start = process_time_ns()
    weights = prior.fit_slots(prior.fit_rows(train)['active'], 'root')
    fit_ms = round((process_time_ns() - start) / 1e6, 3)
    require(digest(weights) == protocol.MODEL, 'guard weights')
    methods = {'guard': prior.extend,
               **{k: partial(origin.strategy, arm=k) for k in origin.ARMS[1:]},
               **{k: fn for k, (fn, _) in extras.items()}}
    rows = list(protocol.cases())
    inputs = [dict(id=i, turns=row['turns']) for i, row in enumerate(rows)]
    result = {}
    for name, method in methods.items():
        outputs, perf = infer(inputs, partial(method, weights=weights))
        require(digest(weights) == protocol.MODEL, 'mutated guard weights')
        arm = project(rows, outputs, perf)
        full = evidence(outputs)
        derivations = sum(origin.SOURCE in item['evidence'] for out in outputs.values()
                          for item in out['argument_candidates'])
        del outputs
        if name == 'guard':
            baseline, guard = full, arm
        result[name] = summary(len(rows), guard, arm, name, fit_ms)
        result[name]['all_turns'] = audit.difference(baseline, full)
        result[name]['origin55_pool_entries'] = derivations
    require(pins == inventory(extras), 'audit inputs changed')
    return dict(**pins, model=protocol.MODEL, arms=result, training_cpu_ms=fit_ms,
                peak_kib=old.peak_rss_kib(), calls=len(rows)*len(methods), generated=0)


def cli(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--extra-sha256', help='Pinned scripts/origin56.py with strategy(..., weights=...)')
    options = parser.parse_args(argv)
    extras = {}
    if options.extra_sha256 is not None:
        target = ROOT / 'scripts' / 'origin56.py'
        require(re.fullmatch('[0-9a-f]{64}', options.extra_sha256)
                and target.is_file() and not target.is_symlink(), 'missing or invalid origin56 pin')
        checked(target, options.extra_sha256)
        from scripts.origin56 import strategy
        require(Path(getsourcefile(strategy)).resolve() == target, 'wrong strategy source')
        extras['origin56'] = strategy, options.extra_sha256
    return experiment(extras)


if __name__ == '__main__':
    print(json.dumps(cli(), sort_keys=True, allow_nan=False, indent=2))
