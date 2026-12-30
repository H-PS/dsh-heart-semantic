"""Compare family-aware history vetoes on train/dev projections. No live hooks."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import process_time_ns

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVC
import threadpoolctl
from threadpoolctl import threadpool_limits

from s90_lanes.eval import api as scoring, dataset
from s90_lanes.eval.dataset import fingerprints, stats
from scripts import history63 as slots
from scripts import recount_selector46, research58, research_frame_v3
from scripts.history63 import base, h
from scripts.research58 import features

ENSEMBLES = ('predicate', 'slot')
MATCHED = ('slot_predicate', 'frame_link', 'frame_predicate')
FRAME_INPUTS = ('predicate', 'frame_link', 'frame_predicate')
PREDICATE_TARGETS = ('predicate', 'slot_predicate', 'frame_predicate')
ARMS = ('base', 'slot', 'slot_vote', 'slot_guard', *MATCHED, 'nearest_rows', 'nearest',
        'predicate', 'predicate_vote', 'predicate_guard', 'intersection', 'swap', 'guard_swap')
FOLDS = 5


def check_partitions(data):
    """Fingerprints are used only to reject overlap, never to form folds or features."""
    train, dev = data
    if {row['family'] for row in train} & {row['family'] for row in dev}:
        raise ValueError('family overlap')
    owners = {}
    for row in (*train, *dev):
        for key in fingerprints(row):
            if owners.setdefault(key, row['family']) != row['family']:
                raise ValueError('cross-family fingerprint')
    if base.digest(data) != base.INPUTS:
        raise ValueError('partition drift')


def describe(turns, out):
    """Produce only decoder-derived feature rows, without accepting any labels."""
    selected = slots.available(turns, out)
    frames = {tuple(event['predicate']): x for event, x in zip(
        out['events'], features(turns, out)[1], strict=True)}
    links = {edge: slots.vector(items[edge], 'both') for edge, items in selected}
    if len(links) != len(selected) or not {edge[0] for edge in links} <= frames.keys():
        raise ValueError('inconsistent slot support')
    swaps = slots.decisions(selected, {}, 'swap', base.proposed(turns, out, 'guard'))
    return frames, links, swaps


def examples(rows, scenes, name):
    """All heads except predicate use the very same ordered, occupied history slots."""
    if name not in ENSEMBLES + MATCHED:
        raise ValueError('unknown supervision')
    samples, labels, groups = [], [], []
    for row, (frames, links, _) in zip(rows, scenes, strict=True):
        truth = ({tuple(e['predicate']) for e in row['gold']['events']}
                 if name in PREDICATE_TARGETS else base.gold(row))
        for key in (frames if name == 'predicate' else links):
            predicate = key if name == 'predicate' else key[0]
            samples.append(frames[predicate] if name in FRAME_INPUTS else links[key])
            labels.append(int((predicate if name in PREDICATE_TARGETS else key) in truth))
            groups.append(row['family'])
    if set(labels) != {0, 1} or len(set(groups)) < FOLDS:
        raise ValueError('insufficient supervision')
    return samples, np.array(labels), np.array(groups)


def split(groups):
    seen = np.zeros(len(groups), dtype=int)
    for fit, held in GroupKFold(n_splits=FOLDS).split(groups, groups=groups):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError('family overlap')
        np.add.at(seen, held, 1)
        yield fit, held
    if not np.all(seen == 1):
        raise ValueError('invalid fold coverage')


def nearest(distances, positive, groups, *, distinct=True):
    """Three distinct negative families must be strictly closer than any positive."""
    if (distances.ndim != 2 or positive.ndim != 1 or groups.shape != positive.shape
            or distances.shape[1] != len(positive)
            or positive.dtype != np.dtype(bool) or not positive.any()
            or not np.isfinite(distances).all() or (distances < 0).any() or (distances > 2).any()):
        raise ValueError('invalid neighborhood')
    closest = distances[:, positive].min(axis=1)
    if not distinct:
        return (distances + 1e-10 < closest[:, None]).sum(axis=1) >= 3
    votes = np.zeros(len(closest), dtype=int)
    for family in set(groups):
        votes += distances[:, groups == family].min(axis=1) + 1e-10 < closest
    return votes >= 3


@dataclass
class Margin:
    encoding: DictVectorizer
    classifier: SVC
    cutoff: float

    @classmethod
    def fit(cls, samples, labels, fit, held):
        if held is not None and set(fit) & set(held):
            raise ValueError('overlapping fit and cutoff samples')
        enc = DictVectorizer(sparse=False)
        model = SVC(kernel='rbf', C=1., gamma='scale').fit(
            enc.fit_transform([samples[index] for index in fit]), labels[fit])
        if model.fit_status_:
            raise ValueError('SVC failed')
        result = cls(enc, model, 0.)
        if held is not None:
            positives = [samples[index] for index in held if labels[index]]
            result.cutoff = min(0., float(result.score(positives).min())) if positives else -float('inf')
        return result

    def score(self, samples):
        values = self.classifier.decision_function(self.encoding.transform(samples))
        if not np.isfinite(values).all():
            raise ValueError('invalid margin')
        return values


def learn(rows, scenes):
    models, inventory = {}, {}
    for name in ENSEMBLES + MATCHED:
        samples, labels, groups = examples(rows, scenes, name)
        start = process_time_ns()
        full = Margin.fit(samples, labels, np.arange(len(labels)), None)
        partitions = list(split(groups)) if name in ENSEMBLES else []
        folds = [Margin.fit(samples, labels, train, held) for train, held in partitions]
        fit_ms = round((process_time_ns() - start) / 1e6, 3)
        models[name] = full, folds
        if name == 'predicate':
            models['neighbors'] = full.encoding.transform(samples), labels == 1, groups
        inventory[name] = dict(
            samples=len(samples), positives=int(labels.sum()), families=len(set(groups)),
            positive_families=len(set(groups[labels == 1])), features=len(full.encoding.feature_names_),
            supervision=base.digest([samples, labels.tolist(), groups.tolist()]), fit_ms=fit_ms,
            held_positives=[int(labels[held].sum()) for _, held in partitions],
            thresholds=[m.cutoff if np.isfinite(m.cutoff) else None for m in folds],
            support=[len(m.classifier.support_) for m in [full, *folds]],
            array_bytes=sum(a.nbytes for m in [full, *folds] for a in
                            (m.classifier.support_vectors_, m.classifier.dual_coef_,
                             m.classifier.intercept_, m.classifier.support_)))
    inventory['neighbor_arrays'] = sum(a.nbytes for a in models['neighbors'])
    return models, inventory


def decisions(scene, models, timing=None):
    frames, links, swaps = scene
    edits = {name: {} for name in ARMS}
    if not swaps.keys() <= links.keys():
        raise ValueError('unavailable swap')
    if not links:
        return edits
    votes = {}
    for name in ENSEMBLES + MATCHED:
        start = process_time_ns()
        full, folds = models[name]
        if len(folds) != (FOLDS if name in ENSEMBLES else 0):
            raise ValueError('missing fold')
        samples = [frames[edge[0]] if name in FRAME_INPUTS else links[edge] for edge in links]
        ordinary = full.score(samples) < 0.
        votes[name] = ordinary
        if timing is not None:
            timing[name].append(process_time_ns() - start)
        if not folds:
            continue
        start = process_time_ns()
        guarded, plain = ordinary.copy(), ordinary.copy()
        for model in folds:
            margin = model.score(samples)
            plain &= margin < 0.
            guarded &= margin < model.cutoff
        votes[name + '_vote'] = plain
        votes[name + '_guard'] = guarded
        if timing is not None:
            timing[name + '_folds'].append(process_time_ns() - start)
        if name == 'predicate':
            start = process_time_ns()
            train, pos, groups = models['neighbors']
            distances = cosine_distances(full.encoding.transform(samples), train)
            votes['nearest'] = nearest(distances, pos, groups)
            if timing is not None:
                timing['nearest'].append(process_time_ns() - start)
            votes['nearest_rows'] = nearest(distances, pos, groups, distinct=False)
    votes['intersection'] = votes['predicate_guard'] & votes['nearest']
    for name, mask in votes.items():
        edits[name] = {edge: None for edge, drop in zip(links, mask, strict=True) if drop}
    edits['swap'] = swaps
    edits['guard_swap'] = edits['predicate_guard'] | swaps
    return edits


def opportunity(rows, outputs, scenes):
    """Scoring only: isolate reachable repairs from impossible gains at fixed support."""
    diagnosis = base.diagnose(rows, outputs)
    counts = Counter(editable_tp=0, editable_fp=0, locked_tp=0, locked_fp=0, repairable=0)
    for row, out, (_, links, swaps) in zip(rows, outputs, scenes, strict=True):
        truth = base.history(base.gold(row))
        predicted = base.history(map(base.key, out['triples']))
        if not links.keys() <= predicted:
            raise ValueError('unselected history link')
        pool = set(map(base.key, out['argument_candidates']))
        for edge, replacement in swaps.items():
            if (edge not in links or edge[1] != 'theme' or edge[2] == replacement
                    or replacement[0] != edge[2][0] or (*edge[:2], replacement) not in pool):
                raise ValueError('invalid repair bound')
        counts.update(editable_tp=len(links.keys() & truth), editable_fp=len(links.keys() - truth),
                      locked_tp=len((predicted & truth) - links.keys()),
                      locked_fp=len(predicted - truth - links.keys()),
                      repairable=sum(edge not in truth and (*edge[:2], replacement) in truth
                                     for edge, replacement in swaps.items()))
    bounds = diagnosis['bounds']
    for key in ('no_proposal', 'rejected_in', 'rejected_out', 'no_link', 'ranking'):
        diagnosis['missed'].setdefault(key, 0)
    best = bounds['hits'] + counts['repairable']
    if (bounds['truth'] - bounds['hits'] != diagnosis['missed'].total()
            or counts['editable_tp'] + counts['locked_tp'] != bounds['hits']
            or counts['editable_fp'] + counts['locked_fp'] != diagnosis['spurious'].total()
            or best > bounds['selected']):
        raise ValueError('inconsistent history bounds')
    counts.update(best_hit=best, best_predicted=best + counts['locked_fp'])
    return dict(diagnosis, keep_drop_swap=counts)


def joint_match(event, target):
    """Diagnostic only: exact roles and every annotated status/source field must agree."""
    actual = {(item['role'], tuple(item['span'])) for item in event['arguments']}
    expected = {(name, tuple(span)) for name, span in target['roles'].items()}
    return (actual == expected
            and event['status'] == target.get('status', target.get('factuality'))
            and all(event.get(name) == target[name] for name in
                    ('source', 'source_span', 'factuality', 'negated', 'quoted', 'hypothetical')
                    if name in target))


def profile(rows, original, projections):
    result = h.summarize(rows, original, projections)
    scores = base.score_all(rows, projections)
    fields = ('role_precision', 'role_recall', 'predicate_precision', 'predicate_recall',
              'predicate_candidate_precision', 'predicate_candidate_recall', 'predicate_candidates_hit',
              'predicate_candidates_gold', 'candidate_pool_per_turn', 'argument_oracle_hit',
              'argument_oracle_coverage', 'historical_wrong_reference_rate', 'turn_accuracy',
              'complete_event_accuracy', 'source_accuracy', 'source_span_accuracy', 'negated_accuracy',
              'quoted_accuracy', 'hypothetical_accuracy', 'negative_accuracy', 'refusal_rate',
              'role_misses', 'attribute_misses', 'by_role')
    result['metrics'].update({key: scores[key] for key in fields})
    errors = Counter(lost=0, bad_role=0, bad_predicate=0)
    status = Counter(changed=0, matched_lost=0, matched_gained=0)
    joint = Counter(targets=0, before=0, after=0, gained=0, lost=0)
    touched, improved, harmed = set(), set(), set()
    for row, old, new in zip(rows, original, projections, strict=True):
        truth = base.gold(row)
        predicates = {tuple(event['predicate']): event for event in row['gold']['events']}
        joint['targets'] += len(predicates)
        removed = set(map(base.key, old['triples'])) - set(map(base.key, new['triples']))
        for edge in removed:
            reason = ('lost' if edge in truth else 'bad_role' if edge[0] in predicates
                      else 'bad_predicate')
            errors[reason] += 1
        if removed:
            touched.add(row['family'])
        if removed & truth:
            harmed.add(row['family'])
        if (set(map(base.key, new['triples'])) - set(map(base.key, old['triples']))) & truth:
            improved.add(row['family'])
        if any(old[key] != new[key] for key in ('candidates', 'argument_candidates')):
            raise ValueError('candidate drift')
        for before, after in zip(old['events'], new['events'], strict=True):
            if before['predicate'] != after['predicate']:
                raise ValueError('predicate drift')
            if any(before.get(key) != after.get(key) for key in
                   ('source', 'source_span', 'factuality', 'negated', 'quoted', 'hypothetical')):
                raise ValueError('claim drift')
            if before != after and (after['status'] != 'unknown' or after['unresolved'] is not True
                                    or after['memory_eligible'] is not False):
                raise ValueError('unsafe projected edit')
            target = predicates.get(tuple(before['predicate']), {})
            expected = target.get('status', target.get('factuality'))
            if target:
                was, now = joint_match(before, target), joint_match(after, target)
                joint.update(before=int(was), after=int(now), gained=int(now and not was),
                             lost=int(was and not now))
            if before['status'] != after['status']:
                status.update(changed=1, matched_lost=int(before['status'] == expected),
                              matched_gained=int(after['status'] == expected))
    delta = result['delta']
    for key in ('added', 'gained', 'removed', 'lost', 'local_added', 'local_gained', 'local_removed', 'local_lost'):
        delta.setdefault(key, 0)
    if (errors.total() != delta['removed'] or errors['lost'] != delta['lost']
            or delta['local_added'] or delta['local_removed']):
        raise ValueError('unaccounted edit')
    return dict(result, removed_by_reason=errors, status_delta=status, joint_exact=joint,
                history_families=dict(edited=len(touched), gained=len(improved), lost=len(harmed)))


def project_folds(train_rows, train_scenes, families, scenes, outputs, folds):
    """The only supervised input is train. Prediction families serve as a disjointness check."""
    if len(train_rows) != len(train_scenes) or not len(families) == len(scenes) == len(outputs):
        raise ValueError('misaligned inputs')
    projected = {name: [None] * len(outputs) for name in ARMS}
    fits, timing, components = [], defaultdict(list), defaultdict(list)
    decisions_cpu = [None] * len(outputs)
    for learn_ids, predict_ids in folds:
        if len(learn_ids) != len(set(learn_ids)):
            raise ValueError('repeated training row')
        if any(not 0 <= i < n for ids, n in ((learn_ids, len(train_rows)), (predict_ids, len(outputs)))
               for i in ids):
            raise ValueError('invalid fold index')
        fitting = [train_rows[index] for index in learn_ids]
        fit_groups = {row['family'] for row in fitting}
        predict_groups = {families[index] for index in predict_ids}
        if fit_groups & predict_groups:
            raise ValueError('prediction family overlap')
        start = process_time_ns()
        models, inventory = learn(fitting, [train_scenes[index] for index in learn_ids])
        fits.append(dict(inventory, ms=round((process_time_ns() - start) / 1e6, 3),
                         fit_rows=len(fitting), prediction_rows=len(predict_ids),
                         fit_families=len(fit_groups), prediction_families=len(predict_groups),
                         partition=base.digest([sorted(fit_groups), sorted(predict_groups)])))
        for index in predict_ids:
            if projected['base'][index] is not None:
                raise ValueError('repeated prediction')
            start = process_time_ns()
            by_arm = decisions(scenes[index], models, components)
            decisions_cpu[index] = process_time_ns() - start
            offset = index % len(ARMS)
            for name in ARMS[offset:] + ARMS[:offset]:
                start = process_time_ns()
                projected[name][index] = slots.project(outputs[index], by_arm[name])
                timing[name].append(process_time_ns() - start)
    if None in decisions_cpu:
        raise ValueError('missing prediction')
    return projected, fits, timing, decisions_cpu, components


def run():
    data = base.datasets()
    check_partitions(data)
    report = {}
    for part, rows in zip(('train_oof', 'dev'), data, strict=True):
        training = part == 'train_oof'
        outputs, decode = h.infer([r['turns'] for r in rows], 'train' if training else 'dev')
        scenes, setup = [], []
        families = np.array([row['family'] for row in rows])
        for row, out in zip(rows, outputs, strict=True):
            start = process_time_ns()
            scenes.append(describe(row['turns'], out))
            setup.append(process_time_ns() - start)
        if training:
            train_rows, train_scenes = rows, scenes
            folds = list(split(families))
        else:
            folds = [(range(len(train_rows)), range(len(rows)))]
        projected, fits, timing, decisions_cpu, components = project_folds(
            train_rows, train_scenes, families, scenes, outputs, folds)
        if base.signature(projected['base']) != base.SIGNATURE['train' if training else 'dev']:
            raise ValueError('baseline changed')
        diagnostics = opportunity(rows, outputs, scenes)
        lengths = defaultdict(list)
        for row, prep, vote in zip(rows, setup, decisions_cpu, strict=True):
            lengths[len(row['turns'])].append(prep + vote)
        report[part] = dict(
            calls=len(rows), slots=sum(len(scene[1]) for scene in scenes), data=stats(rows),
            opportunity=diagnostics, fits=fits,
            decode_cpu=decode, setup_cpu=base.cpu(setup), votes_cpu=base.cpu(decisions_cpu),
            setup_votes_by_turns={str(size): dict(base.cpu(times), calls=len(times))
                                  for size, times in lengths.items()},
            active_cpu={name: dict(base.cpu(times), calls=len(times)) for name, times in components.items()},
            arms={name: dict(profile(rows, outputs, projected[name]), project_cpu=base.cpu(timing[name]))
                  for name in ARMS})
    if base.digest(data) != base.INPUTS:
        raise ValueError('input changed')
    scripts = {module.__name__: sha256(Path(module.__file__).read_bytes()).hexdigest()
               for module in (slots, base, h, research58, research_frame_v3, recount_selector46, scoring, dataset)}
    return dict(report, inputs=base.INPUTS, generated=0, peak_kib=base.peak_rss_kib(),
                engine=outputs[0]['engine_version'], route=research58.BASE, folds=FOLDS,
                python=platform.python_version(), scipy=scipy.__version__, threadpoolctl=threadpoolctl.__version__,
                sklearn=sklearn.__version__, numpy=np.__version__, dependencies=scripts,
                script=sha256(Path(__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    startup_ms = round(process_time_ns() / 1e6, 3)
    with threadpool_limits(limits=1):
        print(json.dumps(dict(run(), startup_cpu_ms=startup_ms), sort_keys=True, allow_nan=False, indent=2))
