"""Train a local subject choice with an explicit null option, then compare on dev."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import process_time_ns

from scripts import study_subject41 as legacy
from s90_integrated.schema import utf16_offsets


def supplement():
    """Synthetic training only. Empty annotations mean no overt local subject."""
    templates = (
        ('刚才有人来过，', '前台', '大概'), ('回到码头，', '领航员', '还是'),
        ('傍晚，', '木匠', '本来'), ('我听人讲', '她', '可能'), ('几天后', '小纪', '真的'),
        ('值班时，', '店长', '已经'), ('你跟我讲', '他', '也会'), ('门铃一响，', '向导', '特别'),
        ('她猜', '我', '一直'), ('我留意到', '他们', '都有点'), ('我观察到', '小云', '好像很'),
        ('你误以为', '她', '不太'), ('我提过', '教练', '也'), ('她瞧出', '我', '仍然'),
        ('', '我旁边的乘客', '也'), ('', '他带的学徒', '一直'), ('', '我的学生', '现在'),
        ('', '你的新邻居', '很'), ('', '她的家长', '已经'), ('', '我前面的司机', '似乎'),
        ('', '我', '比小言还'), ('', '我', '比他更'), ('', '他', '比我更'),
        ('小时候，', '我', '总是'), ('大家都笑了，', '我', '却很'), ('', '我', '这几天有点'),
        ('🍂', '我', '真的'), ('她安慰了我，', '我', '还是有点'), ('', '他', '也'),
        ('难怪', '阿闻', '最近'), ('', '你', '昨天'), ('', '我', '非常'),
        ('', '姑姑', '可能'), ('', '司机', '本来'), ('', '巡检员', '可能会'),
        ('昨晚，', '表妹', '才'), ('她出门了，', '我', '有点'), ('我问他，', '你', '还'),
        ('', '', '怎么这么'), ('', '', '原来一直'), ('', '', '现在也'), ('', '', '有点'),
        ('', '', '还会'), ('', '', '这几天特别'), ('', '', '昨晚也'), ('', '', '实在太'),
    )
    states = ('失望', '吃惊', '高兴', '尴尬', '满意', '伤心', '着急', '兴奋')
    for index, (context, noun, gap) in enumerate(templates):
        for offset in (0, 3):
            state = states[(index + offset) % len(states)]
            left = context + noun + gap
            text = left + state + ('吗？' if not noun else '了。')
            positions = utf16_offsets(text)
            roles = {}
            if noun:
                roles['experiencer'] = [0, positions[len(context)], positions[len(context + noun)]]
            event = dict(predicate=[0, positions[len(left)], positions[len(left + state)]], roles=roles)
            yield dict(turns=[dict(speaker='narrator', text=text)], gold=dict(events=[event]))


def modifiers():
    """Cross role nouns with aspect, time and degree cues independently."""
    contexts = ('刚换班，', '吃饭前，', '', '望着空座，')
    for index, head in enumerate(('厨师', '店主', '领队', '她', '理发师', '小林', '乘务员')):
        for column, gap in enumerate(('本来', '可能', '正在', '非常', '昨天', '最近有点')):
            prefix = contexts[(index + column) % len(contexts)]
            state = ('担忧', '着急', '吃惊', '难受')[(2 * index + column) % 4]
            left = prefix + head + gap
            text = left + state + '。'
            offsets = utf16_offsets(text)
            event = dict(predicate=[0, offsets[len(left)], offsets[len(left + state)]],
                         roles={'experiencer': [0, offsets[len(prefix)], offsets[len(prefix + head)]]})
            yield dict(turns=[dict(speaker='narrator', text=text)], gold=dict(events=[event]))


def choice(samples):
    """Conditional logit, L2 penalty 1/C. Each predicate also sees one zero vector."""
    import numpy as np
    from scipy.optimize import minimize
    from sklearn.feature_extraction import DictVectorizer

    vectors, targets, indices = [], [], []
    for options in samples:
        if not options or any(label not in (0, 1) or 'bias' in vector for vector, label in options):
            raise ValueError('invalid candidates')
        positives = sum(label for _, label in options)
        if positives > 1:
            raise ValueError('ambiguous training target')
        indices.append(len(vectors))
        vectors.append({})
        targets.append(1 - positives)
        for features, label in options:
            vectors.append(dict(features, bias=1))
            targets.append(label)
    if not any(targets[i] == 0 for i in indices):
        raise ValueError('no reachable subject')
    encoder = DictVectorizer()
    matrix = encoder.fit_transform(vectors)
    indices = np.asarray(indices)
    owner = np.repeat(np.arange(len(indices)), np.diff(np.append(indices, len(vectors))))
    labels = np.array(targets)

    def loss(weights):
        scores = matrix @ weights
        logits = scores - np.maximum.reduceat(scores, indices)[owner]
        terms = np.exp(logits)
        sums = np.add.reduceat(terms, indices)
        residual = terms / sums[owner] - labels
        cost = np.log(sums).sum() - logits @ labels + .5 / .35 * (weights @ weights)
        return cost, matrix.T @ residual + weights / .35

    result = minimize(loss, np.zeros(matrix.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError('subject model fit failed')
    weights = {k: round(float(v), 8) for k, v in zip(encoder.get_feature_names_out(), result.x, strict=True)}
    return weights, dict(groups=len(indices), nulls=int(labels[indices].sum()), vectors=len(vectors),
                         iterations=int(result.nit), objective=round(float(result.fun), 8))


def payload(model):
    return (json.dumps(model, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def batches():
    initial = legacy.read_rows('train') + legacy.load('train') + list(legacy.supplemental())
    originals = list(legacy.training(initial, states_only=True))
    path = list(legacy.training(supplement(), states_only=True))
    return originals, originals + path, originals + path + list(legacy.training(modifiers(), states_only=True))


def run(folder=None):
    start = process_time_ns()
    old, extended, all_groups = batches()
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
    report = dict(split='dev', preparation_cpu_ms=round((process_time_ns()-start)/1e6, 3), arms={})
    rows = legacy.read_rows('dev')
    report['arms']['base'] = legacy.measure(rows)
    for name, train, examples in (
        ('choice', choice, old),
        ('point_path', lambda x: legacy.train(x, False), extended),
        ('paired_path', lambda x: legacy.train(x, True), extended),
        ('choice_path', choice, extended),
        ('choice_balanced', choice, all_groups),
    ):
        start = process_time_ns()
        model, stats = train(examples)
        raw = payload(model)
        stats.update(sha256=sha256(raw).hexdigest(), bytes=len(raw), fit_cpu_ms=round((process_time_ns()-start)/1e6, 3))
        if folder:
            (folder / (name + '.json')).write_bytes(raw)
        report['arms'][name] = dict(train=stats, **legacy.measure(rows, model, states_only=True))
        if name == 'choice_balanced':
            report['arms']['margin'] = legacy.measure(rows, model, states_only=True, margin=True)
            report['arms']['no_expansion_margin'] = legacy.measure(rows, model, states_only=True, expand=False, margin=True)
            report['arms']['no_expansion'] = legacy.measure(rows, model, states_only=True, expand=False)
    report['training_process_peak_kib'] = getrusage(RUSAGE_SELF).ru_maxrss
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', type=Path)
    args = parser.parse_args()
    result = run(args.models)
    args.output.write_bytes(payload(result))
    for name, arm in result['arms'].items():
        m = arm['metrics']
        p = arm['perspective41']
        print(name, *(m[k] for k in ('role_hit', 'role_predicted', 'role_f1', 'strict_complete_event_accuracy')),
              m['by_domain']['daily']['role_f1'], p['exact_subject'], p['life']['all']['tp'], p['life']['all']['fp'],
              p['emotion']['all']['tp'], p['emotion']['all']['fp'])
