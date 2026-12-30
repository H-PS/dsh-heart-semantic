"""Paired synthetic history probes. Freeze the protocol before running either decoder.

Only one role is annotated in the last turn of each dialogue. All history
links of that role in the turn are in scope, including on spurious predicates.
This is a targeted diagnostic, not a substitute for full dialogue scoring.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns

from scripts import history51_support as study
from scripts.history51_support import old, prior
from scripts.recount_selector45 import digest
from s90_integrated.schema import validate_result, validate_span
from s90_lanes.eval.dataset import fingerprints, surface

FOLDER = old.audit.ROOT
PIN = FOLDER / 'BLIND55-freeze.json'
MODEL = '029f91787dd1933d3f1542ace9b21cedd747aa93561c9a0f1ed78a45ac860c48'

# Each family has a positive continuation and a competing continuation.
# @ marks the exact source, * the target predicate. Neither is passed to inference.
# Null cases with a marked predicate have an explicit local referent. Cases
# without a marker are deliberately eventless. Texts are original fiction.
THEMES = (
    ('local', ('A🧵我缝好了@布袋@。',), 'B要先*洗*吗？', 'B桌布要先*洗*吗？'),
    ('local', ('B@银耳羹@熬好没？',), 'A我*熬*好了。', 'A我只*熬*了南瓜粥。'),
    ('quote', ('B店主说：“我寄了竹笛。”', 'B我倒是寄了@陶埙@。'), 'A没*碎*吧？', 'A那只碗没*碎*吧？'),
    ('revision', ('A我要带橙汁。', 'A说错了，我要带@酸梅汤@。'), 'B够*喝*吗？', 'B冰水够*喝*吗？'),
    ('withdraw', ('A我买了铜铃。', 'A我撤回上一句。', 'A我其实买了@竹哨@。'), 'A还没*吹*过。', 'A长笛我还没*吹*过。'),
    ('local', ('A你修好@手摇风扇@了吗？',), 'B*修*好了。', 'B我只*修*了闹钟。'),
    ('delay', ('A那套@旧邮票@还在吗？', 'B让我想想。', 'A好。', 'B哦对。', 'A嗯？'),
     'B去年就*卖*掉了。', 'B去年我*卖*了台灯。'),
    ('quote', ('A阿泽说：“饼干太干。”', 'A🥭我倒是买了@芒果干@。'), 'B*甜*吗？', 'B🍉西瓜*甜*吗？'),
    ('revision', ('B我订了面包。', 'B更正一下，我订了@芝麻酥@。'), 'B🛵明天才*送*到。', 'B好吧。'),
    ('withdraw', ('B我借了乐谱。', 'B刚才那句作废。', 'B我借的是@散文集@。'), 'A已经*读*完了吗？', 'A哦。'),
    ('local', ('B@彩色胶片@洗出来了吗？', 'A嘿嘿。'), 'A昨晚*洗*好了。', 'A昨晚我*洗*了窗帘。'),
    ('local', ('A🥣我蒸了@芋头糕@。',), 'A还是有点*硬*。', 'A馒头有点*硬*。'),
)
PLACES = (
    ('local', ('A你到@青石桥@了吗？',), 'B刚*到*。', 'B我*到*北门了。'),
    ('quote', ('B她说：“我去画廊。”', 'B那你去@皮影馆@吗？'), 'A周六*去*。', 'A我周六*去*花市。'),
    ('revision', ('A去沙滩吗？', 'A不对，我想问去@灯塔@吗？'), 'B我也*去*。', 'B我*去*山顶。'),
    ('withdraw', ('B我在北街等你。', 'B撤回上一句。', 'B我改在@钟楼下@等你。'), 'B我*到*了。', 'B我*到*车站了。'),
    ('local', ('A🛶你是住在@渔村@吗？',), 'B对，我*住*了三年。', 'B我在老城*住*了三年。'),
    ('local', ('B搬到@江南巷@了吗？', 'A哈哈。'), 'A我早就*搬*了。', 'A我*搬*到水井街了。'),
    ('delay', ('B你今晚会来@花房@吗？', 'A稍等。', 'B好的。', 'A抱歉。', 'B没事。'),
     'A我八点*来*。', 'A我八点*来*剧场。'),
    ('quote', ('A小郑说：“去夜市吧。”', 'A我想去@天文台@。'), 'A🪐我明晚就*去*。', 'A我明晚*去*公园。'),
    ('revision', ('B我们在礼堂见。', 'B我说错了，在@侧门@见。'), 'A我马上*到*。', 'A好的。'),
    ('withdraw', ('A我回木屋。', 'A这句撤回。', 'A我今晚回@宿舍@。'), 'A我十点才*回*。', 'A👌。'),
    ('local', ('B@西堤码头@你去过吗？',), 'A我只*去*过一次。', 'A我只*去*过渔场。'),
    ('local', ('A🚲我们在@白塔公园@见面吧。',), 'A我先*到*了。', 'A我*到*中山路了。'),
)
BACKGROUND = (
    'A我刚给薄荷浇水。', 'B今天没下雨吗？', 'A没呢。', 'B我上次买的花盆有裂缝。', 'A换了吗？',
    'B嗯。', 'A午饭想吃点什么？', 'B米线吧。', 'A米线卖完了。', 'B那煮面吧。',
    'B等一下。', 'A嗯？', 'B我昨天去旧书摊了。', 'A有收获吗？', 'B没有。', 'A可惜。',
    'A刚才谁在喊？', 'B小葛说：“别开窗。”', 'A哦好。', 'B等等，我听错了。', 'A怎么啦？',
    'B他说的是“别关窗”。', 'A知道啦。', 'B我得去接电话。', 'A行。',
    'A我刚才梦见海边了。', 'B冷吗？', 'A不冷。', 'B我周末想去看海。', 'A别忘带帽子。',
    'B算了，还是在家画画。', 'A也好。', 'A你收好颜料了吗？', 'B🌿收好了。', 'A我换了新画笔。',
    'B借我看看。', 'A明天给你。', 'B谢谢。', 'A等一下。', 'B嗯。',
    'A晚风真舒服。', 'B是呀。', 'A楼下的灯亮了。', 'B我先回屋啦。', 'A好。',
    'B我又回来啦。', 'A欢迎。', 'B今天挺忙。', 'A辛苦了。',
)


def require(ok, error):
    if not ok:
        raise ValueError(error)


def unmark(text, mark, index):
    if mark not in text:
        return text, None
    left, word, right = text.split(mark)
    start = len(left.encode('utf-16-le')) // 2
    require(bool(word), 'empty mark')
    return left + word + right, (index, start, start + len(word.encode('utf-16-le')) // 2)


def cases():
    for role, examples in [('theme', THEMES), ('location', PLACES)]:
        for i, (group, history, yes, no) in enumerate(examples):
            size = (0, 20, 50)[i % 3]
            prefix = () if not size else BACKGROUND[:size - len(history) - 2] + ('B换个话题。',)
            for positive, target in ((True, yes), (False, no)):
                turns, anchors = [], []
                for j, raw in enumerate(prefix + history + (target,)):
                    text, anchor = unmark(raw[1:], '@' if j < len(prefix)+len(history) else '*', j)
                    require('@' not in text and '*' not in text, 'stray annotation')
                    turns.append(dict(speaker=raw[0], text=text))
                    if anchor:
                        anchors.append(anchor)
                require(len(anchors) in (1, 2) and (not positive or len(anchors) == 2), 'missing anchor')
                src = anchors[0]
                pred = anchors[1] if len(anchors) == 2 else None
                require(src[0] < len(turns)-1 and (not pred or pred[0] == len(turns)-1), 'misplaced mark')
                yield dict(turns=turns, role=role, source=src, predicate=pred, positive=positive,
                           family=f'{role}/{i}', group=group, length=size or 'short',
                           speaker='same' if turns[src[0]]['speaker'] == turns[-1]['speaker'] else 'other')


def manifest():
    rows = list(cases())
    train, dev = old.datasets()
    seen = {item for r in train+dev for item in fingerprints(r)}
    for row in rows:
        gold = dict(events=[dict(predicate=row['predicate'], roles={row['role']: row['source']}
                                 if row['positive'] else {})] if row['predicate'] else [])
        keys = set(fingerprints(dict(turns=row['turns'], gold=gold)))
        require(seen.isdisjoint(keys), 'dialogue or masked frame overlap')
        seen.update(keys)
    return dict(cases=len(rows), families=len({r['family'] for r in rows}), rows=digest(rows),
                script=sha256(Path(__file__).read_bytes()).hexdigest(), route=digest(study.inventory()),
                train=digest(train), dev=digest(dev), guard_model=MODEL)


def project(row, out):
    turns = row['turns']
    validate_result(out, turns)
    index, role = len(turns)-1, row['role']
    candidates = [tuple(c['predicate']) for c in out['candidates']]
    events = [tuple(e['predicate']) for e in out['events']]
    pool = [old.key(item) for item in out['argument_candidates']]
    triples = [old.key(item) for item in out['triples']]
    bindings = [(tuple(e['predicate']), a['role'], tuple(a['span']))
                for e in out['events'] for a in e['arguments']]
    require(all(len(xs) == len(set(xs)) for xs in (events, candidates, pool, triples)), 'duplicate')
    require(set(events) <= set(candidates) and sorted(bindings) == sorted(triples)
            and set(triples) <= set(pool), 'unpublished binding')
    for p, _, s in pool:
        validate_span(s, turns)
        require(p in candidates and s[0] <= p[0], 'future or orphan')
    require(max(Counter((p, r) for p, r, _ in pool).values(), default=0) <= 4, 'slot overflow')

    def scope(values):
        return sorted([p, s] for p, r, s in values if r == role and p[0] == index and s[0] < index)

    return dict(candidates=sorted(p for p in candidates if p[0] == index),
                events=sorted(p for p in events if p[0] == index),
                eligible=sorted(tuple(e['predicate']) for e in out['events']
                                if e['memory_eligible'] and e['predicate'][0] == index),
                pool=scope(pool), emitted=scope(triples))


def score(row, obs):
    """Recount one last-turn historical role from the projected evidence."""
    p, s = row['predicate'], row['source']
    proposed, events, eligible = (set(map(tuple, obs[k])) for k in ('candidates', 'events', 'eligible'))
    pool, predicted = ({(tuple(q), tuple(a)) for q, a in obs[k]} for k in ('pool', 'emitted'))
    require(eligible <= events <= proposed and predicted <= pool, 'invalid projection')
    for field, values in zip(('candidates', 'events', 'eligible', 'pool', 'emitted'),
                             (proposed, events, eligible, pool, predicted)):
        require(len(values) == len(obs[field]), 'duplicate projection')
    for q in proposed:
        require(surface(row['turns'], q) and q[0] == len(row['turns'])-1, 'unscored turn')
    for q, a in pool:
        require(q in proposed and surface(row['turns'], a) and a[0] < q[0], 'invalid edge')
    require(all(q in events for q, _ in predicted), 'unselected edge')
    expected = {(p, s)} if row['positive'] else set()
    errors = predicted - expected
    stats = Counter(cases=1, gold=len(expected), offered=len(pool), covered=len(pool & expected),
                    predicted=len(predicted), hit=len(predicted & expected), wrong=len(errors),
                    wrong_eligible=sum(q in eligible for q, _ in errors),
                    wrong_predicate=sum(q != p for q, _ in errors),
                    wrong_source=sum(q == p for q, _ in errors),
                    exact=int(predicted == expected), negative_alarm=int(not expected and bool(predicted)))
    if p:
        stats.update(annotated=1, proposed=int(p in proposed), selected=int(p in events))
    else:
        stats.update(eventless=1, eventless_alarm=int(bool(events)))
    if expected:
        reason = ('no_predicate' if p not in proposed else 'not_selected' if p not in events
                  else 'no_argument' if not expected <= pool else 'wrong_choice'
                  if not expected <= predicted else 'hit')
        stats['positive_' + reason] += 1
        stats['reachable'] += int(expected <= pool and p in events)
    return stats


def recount(observations):
    groups = defaultdict(Counter)
    for row, obs in zip(cases(), observations, strict=True):
        stats = score(row, obs)
        for key in ('all', row['role'], row['group'], str(row['length']), row['speaker'],
                    'positive' if row['positive'] else 'negative'):
            groups[key].update(stats)
    return groups


def experiment(strategy=None, candidate_id=None):
    require((strategy is None) == (candidate_id is None), 'candidate identity required')
    frozen = manifest()
    require(frozen == json.loads(PIN.read_bytes()), 'freeze changed')
    _, train, _ = prior.manifest()
    start = process_time_ns()
    weights = prior.fit_slots(prior.fit_rows(train)['active'], 'root')
    cpu = (process_time_ns() - start) / 1e6
    require(digest(weights) == MODEL, 'guard drift')
    arms = dict(guard=partial(prior.extend, weights=weights))
    if strategy is not None:
        arms['candidate'] = strategy
    rows = list(cases())
    inputs = [dict(id=i, turns=r['turns']) for i, r in enumerate(rows)]
    results = {}
    for name, refine in arms.items():
        batch = deepcopy(inputs)
        with study.guarded(True):
            outputs, perf = old.run(batch, refine)
        require(batch == inputs and list(outputs) == list(range(len(inputs))), 'batch changed')
        observations = [project(r, out) for r, out in zip(rows, outputs.values(), strict=True)]
        results[name] = dict(**perf, signature=old.reference.signature(outputs.values()),
                             metrics=recount(observations), observations=observations)
    require(frozen == manifest(), 'inputs changed')
    return dict(freeze=sha256(PIN.read_bytes()).hexdigest(), candidate=candidate_id,
                generated=0, calls=len(arms)*len(rows), guard_fit_cpu_ms=round(cpu, 3),
                peak_kib=old.peak_rss_kib(), arms=results)


if __name__ == '__main__':
    print(json.dumps(experiment(), allow_nan=False, sort_keys=True))
