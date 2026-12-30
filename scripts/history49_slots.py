"""One-hop antecedents with explicit NULL competition. Train/dev only, CPU shadow."""
from collections import Counter, defaultdict
from functools import partial
from hashlib import sha256
import json
from math import exp
from pathlib import Path
from time import process_time_ns

from scripts import history48_probe as old
from scripts.research_slots16 import fit_slots
from s90_lanes.argument import link
from s90_lanes.argument.spans import predicate_kind
from s90_lanes.eval.api import score_all

REFERENCE = old.audit.ROOT / 'HISTORY48-dev.json'
REFERENCE_HASH = '5f2a2c1c3ee784f24ac817aed0ab31b144caadc007327f30f6a210f6e8f02f95'
METHODS = ('equal', 'root', 'balanced')
POLICIES = ('gold', 'active', 'all')
MARK = 'history49:slot'


def slot(item):
    p, r, _ = old.key(item)
    return p, link._SLOTS[r]


def proposals(data, base):
    """Just new options, with the local and historical competition at the target."""
    turns, candidates, _, _ = data
    local, prior = Counter(), Counter()
    predicate = {tuple(c['span']): c for c in candidates}
    for item in base:
        k = slot(item)
        existing = local if k[0][0] == item['span'][0] else prior
        existing[k] = max(existing[k], item['confidence'])
    raw = [t['text'].encode('utf-16-le') for t in turns]
    for item, features, _ in old.propose(*data, base, 'all'):
        p, role, s = old.key(item)
        t, start, end = p
        kind = predicate_kind(raw[t][2 * start:2 * end].decode('utf-16-le'))
        active = 'fusion:alternative' not in predicate[p]['evidence']
        k = slot(item)
        features.update(target_active=int(active), local_rival=local[k], history_rival=prior[k],
                        occupied_local=int(local[k] > .5), occupied_history=int(prior[k] > .5))
        features['type:' + kind] = 1
        yield k, item, features


def fit_rows(rows):
    samples = {policy: [] for policy in POLICIES}
    for i, row in enumerate(rows):
        data = old.scene(row['turns'])
        base = old.REFINE(*data, state_model=old.state_model(),
                          extra_states=old.extra_states(*data[:2], old.load_model()))
        truth = old.gold(row)
        predicates = {tuple(e['predicate']) for e in row['gold']['events']}
        for k, item, vec in proposals(data, base):
            sample = ((i, k), vec, int(old.key(item) in truth))
            samples['all'].append(sample)
            if k[0] in predicates:
                samples['gold'].append(sample)
            if k[0] in predicates or vec['target_active']:
                samples['active'].append(sample)
    return samples


def posterior(weights, features):
    """Normalize all new antecedents and the zero-logit no-change option together."""
    logits = [weights['bias'] + sum(weights.get(k, 0.) * v for k, v in vec.items()) for vec in features]
    offset = max([0., *logits])
    masses = [exp(logit - offset) for logit in logits]
    total = exp(-offset) + sum(masses)
    return [mass / total for mass in masses]


def extend(turns, candidates, arguments, context, *, weights, **options):
    data = turns, candidates, arguments, context
    base = old.REFINE(*data, **options)
    groups = defaultdict(list)
    for k, item, vec in proposals(data, base):
        groups[k].append((item, vec))
    additions = []
    for options in groups.values():
        scores = posterior(weights, [vec for _, vec in options])
        best = max(range(len(options)), key=lambda i: (scores[i], old.key(options[i][0])))
        item = options[best][0]
        additions.append(dict(item, confidence=round(scores[best], 6), evidence=[*item['evidence'], MARK]))
    return base + additions


def manifest():
    snapshot = REFERENCE.read_bytes()
    if sha256(snapshot).hexdigest() != REFERENCE_HASH:
        raise ValueError('changed input reference')
    report = json.loads(snapshot)
    train, dev = old.datasets()
    if (old.audit.digest(train) != report['train_sha256'] or old.audit.digest(dev) != report['dev_sha256']
            or sha256(Path(old.__file__).read_bytes()).hexdigest() != report['script']):
        raise ValueError('unexpected train/dev or one-hop implementation')
    return report, train, dev


def evaluate(rows, outputs, baseline):
    """Check both aggregate and per-edge changes against the frozen scorer."""
    report = old.inspect(rows, outputs, baseline)
    counted = score_all(rows, [outputs[row['id']] for row in rows])
    for key, value in {**report['metrics'], **report['counts']}.items():
        if key in counted and counted[key] != value:
            raise ValueError('discrepant metric: ' + key)
    harm = Counter()
    for row in rows:
        current = outputs[row['id']]
        before = baseline[row['id']]
        expected = {tuple(e['predicate']): e for e in row['gold']['events']}
        if max(Counter((tuple(x['predicate']), x['role']) for x in current['argument_candidates']).values(),
               default=0) > link._LIMIT:
            raise ValueError('exceeded slot budget')
        prior = {tuple(e['predicate']): e for e in before['events']}
        for event in current['events']:
            p = tuple(event['predicate'])
            target = expected.get(p)
            previous = prior.get(p, {})
            if event['memory_eligible'] and not previous.get('memory_eligible'):
                harm['extra_eligibility'] += 1
            if event['factuality'] == 'asserted' and previous.get('factuality') != 'asserted':
                harm['new_false_assertion' if not target else 'new_nonasserted_as_asserted'
                     if target['factuality'] != 'asserted' else 'new_true_assertion'] += 1
    return dict(report, signature=old.reference.signature(outputs.values()), introduced=harm)


def experiment():
    reference, train, dev = manifest()
    start = process_time_ns()
    samples = fit_rows(train)
    models = {policy + '_' + method: fit_slots(batch, method)
              for policy, batch in samples.items() for method in METHODS}
    heads, counts = old.train(train)
    if {name: old.audit.digest(model) for name, model in heads.items()} != reference['model_sha256']:
        raise ValueError('old head drift')
    training = (process_time_ns() - start) / 1e6
    methods = {'base': old.REFINE,
               **{'independent_' + name: partial(old.extend, mode='all', budget=1, weights=model)
                  for name, model in heads.items()},
               **{name: partial(extend, weights=model) for name, model in models.items()}}
    arms = {}
    for name, strategy in methods.items():
        outputs, cpu = old.run(dev, strategy)
        if name == 'base':
            baseline = outputs
        arm = evaluate(dev, outputs, baseline)
        if name == 'base' or name.startswith('independent_'):
            source = reference['arms'][name.removeprefix('independent_')]
            if any(old.audit.digest(arm[key]) != old.audit.digest(source[key]) for key in
                   ('metrics', 'counts', 'history', 'risk', 'new_history_errors')):
                raise ValueError('historical control drift: ' + name)
        arms[name] = arm | cpu
    return dict(script=sha256(Path(__file__).read_bytes()).hexdigest(),
                engine=baseline[dev[0]['id']]['engine_version'], reference=REFERENCE_HASH,
                train=old.audit.digest(train), dev=old.audit.digest(dev), calls=len(dev)*len(arms), generated=0,
                training_cpu_ms=round(training, 3), train_classes=counts,
                samples={name: dict(groups=len({s[0] for s in batch}), rows=len(batch),
                                    hits=sum(s[2] for s in batch)) for name, batch in samples.items()},
                weights={name: old.audit.digest(model) for name, model in models.items()},
                arms=arms, peak_kib=old.peak_rss_kib())


if __name__ == '__main__':
    print(json.dumps(experiment(), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2))
