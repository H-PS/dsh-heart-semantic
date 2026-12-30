"""Cross current predicate competition with train-only link costs and frame support."""
import json
from resource import RUSAGE_SELF, getrusage
from unittest.mock import patch

from s90_lanes.joint import api as joint
from s90_lanes.predicate.api import predict_engine_candidates
from scripts import research_spans_v3 as study


def compare():
    train, dev = study.read_rows('train'), study.read_rows('dev')
    if {row['family'] for row in train} & {row['family'] for row in dev}:
        raise ValueError('train/dev family overlap')
    original = study.link.train(legacy=True)
    with patch.object(study, 'predict_candidates', predict_engine_candidates):
        models, stats = study.train_rankers(train, [[]] * 5, 0, source='link')
    arms = {'legacy': original, **{key: dict(original, history=model['history'])
                                  for key, model in models.items()}}
    if arms['balanced'] != study.link.coefficients('role_rank'):
        raise RuntimeError('balanced training did not reproduce installed coefficients')
    for left, right in [('legacy', 'balanced'), ('legacy', 'sqrt'), ('balanced', 'sqrt')]:
        first, second = arms[left]['history'], arms[right]['history']
        average = {key: (first.get(key, 0) + second.get(key, 0)) / 2 for key in first | second}
        arms[left + '-' + right] = dict(original, history=average)
    score = joint._frame_confidence

    def local(predicate, selected, rejected):
        current = predicate['predicate'][0]
        return score(predicate, [item for item in selected if item['span'][0] == current],
                     [item for item in rejected if item['span'][0] == current])

    def strongest(predicate, selected, rejected):
        return max(score(predicate, selected, rejected), local(predicate, selected, rejected))

    reference = None
    report = {}
    for policy in (score, local, strongest):
        for name, weights in arms.items():
            if '-' in name and policy != score:
                continue
            with patch.object(joint, '_frame_confidence', policy):
                metrics, group = study.trial(dev, [], 0, weights, reference, source='link')
            reference = reference or group
            report[policy.__name__ + ':' + name] = {key: value for key, value in metrics.items()
                                                   if key not in ('attribute_misses', 'by_role')}
    return dict(fit=stats, trials=report, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    print(json.dumps(compare(), indent=2, sort_keys=True))
