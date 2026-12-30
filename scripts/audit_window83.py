"""Frozen synthetic stress test for the public turn-credit/1 predicate route."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VERSION = 'turn-credit/1'
MAIN = (20, 50, 51, 112)
EDGES = (19, 20, 50, 51, 52, 65, 66, 67, 83, 100, 101, 112)
LENGTHS = sorted(set(EDGES) | {size - 1 for size in EDGES})
HORIZON = 50
CAP = 192
CHECKPOINTS = (20, 50, 51, 64, 65, 66, 83, 100, 112)
Span = tuple[int, int, int]


@dataclass(frozen=True)
class Story:
    load: str
    beats: tuple[str, ...]
    fragments: str


STORIES = {
    'observatory': Story('sparse', (
        '🌒我刚[校准]了赤道仪。', '等等，西边那架根本没[通电]。', '那就先[盖上]镜盖。',
        '我[擦]了短筒的目镜。', '长筒那支呢？', '🔭也[擦]了。',
        '群里说“已经[关]天窗了”，其实只[关]了半扇。', '再[起雾]的话咱就[撤]。',
        '🛰️过了两点，我才[拍到]木星。',
    ), '老周[架]三脚架 我把星图[摊开] 调焦环[卡住]了 风[停]了 头灯别[开] '
       '东侧有云[飘过] 我[数]了三颗流星 记得[调暗]屏幕 值班员[锁]了铁门 '
       '电池倒着[装]了 快门线[断]了 你[带]手套了吗 穹顶[转]得慢 远处的路灯[亮]了'),
    'bicycle': Story('sparse', (
        '后胎怎么又[漏气]了？', '🚲我昨晚[换]的是气门芯，不是内胎。', '还没[补]呢。',
        '我给小折[打]了气。', '那辆公路车呢？', '也刚[充满]。',
        '师傅原话是“不要[拧]”，我可没[碰]。', '要是链条再[掉]就[推]回去吧。',
        '🧰刚才试了一圈，这次[刹]得住。',
    ), '我[卸]了脚踏 反光条[翘]了 车筐先[留]着 你[捏]一下后闸 小孩[按]车铃 '
       '别把坐垫[抬高] 辐条[松]了 车店周三[歇业] 红车[借给]邻居了 '
       '咱俩[绕开]石子路 零件[泡]在油里 你[收]一下扳手 车灯[闪]了两下 前轮[蹭]挡泥板'),
    'archive': Story('mixed', (
        '我妈还[留]着外公那张船票。', '📜不对，票是姨婆[寄]来的，别[扔]。', '先[扫描]背面吧。',
        '小姨给黑白照[编]了号。', '彩照呢？', '🗂️下午才[整理]。',
        '她说“我没[撕]信封”，是胶水[干]了。', '要是找不着就从账簿里[核对]日期。',
        '🧑‍🦳舅公把那枚旧邮戳[认出来]了。',
    ), '小姨[翻]相册 我[铺]了棉纸 馆员[戴]好手套 蓝墨水[褪色]了 表姐[读]信 '
       '她[抄]下了旧地址 年份别[猜] 这卷底片没[曝光] 我们[核对]过名单 '
       '扫描仪[预热]呢 我[标]了页码 先[压平]折角 你[听]这段磁带 捐赠人[签字]了'),
    'garden': Story('mixed', (
        '🪴这棵柠檬居然[开花]了！', '邻居并没有[摘]，是风[吹落]的。', '先[捡]几个看看。',
        '我给南窗的薄荷[浇水]了。', '北窗那盆呢？', '还没[浇]。',
        '群里说“快[喷药]”，后来又改口让大家[等等]。', '要是今晚[降温]，记得[搬进来]。',
        '昨晚🪻小满把一半苗[移栽]到了楼下。',
    ), '菜青虫[啃]叶子 爷爷[剪]枯枝 土都[裂]了 我[垫]了个碟子 早市老板[送]了种子 '
       '我[拔]了两棵草 向日葵[歪]了 先别[施肥] 你[量]过株距吗 蜜蜂[飞走]了 '
       '猫把花盆[碰倒]了 香菜[发芽]啦 我[搭]个小架子 藤蔓[缠]着栏杆'),
    'stage': Story('burst', (
        '今晚[彩排]还用那段独白吗？', '🎭小鹿说“别[拉]幕”，我却听成了“别[打]光”。', '已经[熄灯]了。',
        '阿夏今天[背]完了第一场的台词。', '第二场呢？', '🎙️只[背]了一半。',
        '“要[换]角”是传闻，导演没[点头]。', '如果麦克风[失灵]就[举]手示意。',
        '谢幕前🕺他们临时[删掉]了那个转身。',
    ), '阿鹿[甩]披风 场务[挪]木箱 老宋[拉]幕布 鼓手[敲]了三下 主角[退场] '
       '观众[鼓掌] 我们[合唱] 副导[喊]停 领舞[转]了半圈 面具[滑落]了 '
       '小夏[试]耳返 道具组[挂]灯笼 后排[笑]了 我[鞠躬] 台词别[改] 谁[拿]扇子'),
    'kiln': Story('burst', (
        '我把杯底的字[刻反]了。', '🏺没[摔]，裂纹本来就在。', '打算重新[拉坯]。',
        '我给几个小杯[上釉]了。', '大碗呢？', '🧑‍🎨也[涂]了两遍。',
        '他喊“先[开]窑”，马上又[摆手]，还太热。', '这次若[烧成]了就[送]给老师。',
        '师姐🧤用铜丝把那块泥[切开]了。',
    ), '学徒[揉]泥 老板[称]瓷粉 转盘[停]了 大家[捏]小鸟 我[修]杯口 '
       '底座[塌]了 师姐[试]新色 你[添]点水 釉料[沉淀]了 窑温[升高] 师傅[关]风门 '
       '我[磨]底足 颜料[洒]了 杯把[脱落]了 别[碰]湿坯 两人[搬]木架'),
    'ferry': Story('dense', (
        '🚢刚[靠岸]就[停航]了？', '有人说“船[开]了”，实际只[鸣笛]了一声。', '刚[解开]第一根缆。',
        '船员[清点]了上层的救生衣。', '底舱的呢？', '🛟刚[数]过。',
        '广播说“[改签]”，不是“[退票]”，别去错窗口。', '等潮水[退]了再[下船]。',
        '🦺老严先[扶]孩子过桥，又回去[搬]箱子。',
    ), '水手[抛]缆 我[刷]卡 雾[散]了 船长[挥手] 老严[收]跳板 旅客[排队] '
       '他[检查]舱门 卡车[倒]上甲板 保安[吹]哨 大伙[挤]进客舱 船尾[冒]烟 '
       '小孩[追]海鸥 我[系]好鞋带 工作人员[验票] 渔船[掉头] 别[倚]栏杆'),
    'bakery': Story('dense', (
        '我[揉]了面，🥖你[烤]第一炉吧。', '别[关]烤箱，第二盘还没[进]去呢。', '已经[调低]十度了。',
        '晨班把小餐包[装袋]了。', '全麦的那批呢？', '🥯还在[晾]。',
        '店长说“[减]糖”，不是让你[换]糖。', '要是香草[用完]了就[加]肉桂。',
        '👩🏽‍🍳师傅尝了一口，又往馅里[挤]了点柠檬汁。',
    ), '我[打]鸡蛋 你[筛]面粉 黄油[融化]了 学徒[刷]蛋液 厨师[切]苹果 '
       '烤盘[烫]手 奶油[溢]出来了 她[撒]芝麻 师傅[捏]花边 冰箱[结霜]了 '
       '前台[接]订单 顾客[催]单 小周[擦]柜台 咱俩[分]面团 老板[换]招牌 他[冲]咖啡'),
}

ASIDES = ('对了快递[到]了', '楼下又[下雨]啦', '手机[震]了两下', '刚才谁[敲门]',
          '晚上咱们[吃]面吧', '可别[赶]末班车', '门口的猫[跑]了', '我[订]了明早的票')
SILENCE = ('嗯', '哦', '唔', '啊', '诶', '嗯嗯', '噢', '欸', '咦', '嗯哼', '喔', '嗷', '…', '🤔', '👀')


@dataclass(frozen=True)
class Line:
    speaker: str
    text: str
    mode: str
    targets: tuple[Span, ...]


def units(text):
    return len(text.encode('utf-16-le')) // 2


def line(turn, marked, mode):
    parts = re.split(r'[\[\]]', marked)
    assert len(parts) % 2 and marked.count('[') == marked.count(']')
    text = parts[0]
    targets = []
    for word, rest in zip(parts[1::2], parts[2::2]):
        assert word
        targets.append((turn, units(text), units(text + word)))
        text += word + rest
    assert bool(targets) == (mode not in ('silent', 'ellipsis'))
    return Line(('user', 'assistant')[turn % 2], text, mode, tuple(targets))


def history(story, seed):
    rng = random.Random(seed)
    anchors = dict(zip(CHECKPOINTS, story.beats, strict=True))
    fragments = story.fragments.split()
    quiet = [sound + ending for sound in SILENCE for ending in ('。', '？', '……', '！', '~', '…', '。🌙', '～')]
    rng.shuffle(quiet)
    lines = []
    seen = set()
    for number in range(1, max(MAIN) + 1):
        wave = 12 <= number <= 18 or 30 <= number <= 46 or 68 <= number <= 81 or 91 <= number <= 110
        dense = number == 67 or story.load == 'dense' or (story.load == 'burst' and wave)
        mode = 'explicit'
        if number in anchors:
            marked = anchors[number]
            if number == 65:
                mode = 'ellipsis'
            elif number in (51, 66):
                mode = 'subject_out'
        elif number in (19, 52) or (not dense and rng.random() < {'sparse': .72, 'mixed': .16, 'burst': .43}[story.load]):
            mode, marked = 'silent', quiet.pop()
        else:
            width = rng.randint(6, 8) if dense else rng.randint(1, 2 if story.load == 'sparse' else 4)
            for attempt in range(100):
                clauses = rng.sample(fragments, width)
                if rng.random() < .24:
                    clauses.insert(rng.randrange(width + 1), rng.choice(ASIDES))
                prefix = rng.choice(('🫧', '🔔', '💬', '🧑‍🔧')) if rng.random() < .23 else ''
                marked = prefix + rng.choice(('，', '；', '。')).join(clauses) + '。'
                if re.sub(r'[\[\]]', '', marked) not in seen:
                    break
        entry = line(number - 1, marked, mode)
        assert entry.text not in seen
        seen.add(entry.text)
        lines.append(entry)
    return lines


def corpus():
    return {name: history(story, 83000 + index) for index, (name, story) in enumerate(STORIES.items())}


def recent(lines, size):
    return range(max(0, size - HORIZON), size)


def probes(lines, size):
    return {span for turn in recent(lines, size) for span in lines[turn].targets}


def digest(item):
    payload = json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def manifest(data):
    content = {name: [asdict(entry) for entry in lines] for name, lines in data.items()}
    return {
        'sha256': digest(content), 'route': VERSION, 'main': MAIN, 'edges': EDGES,
        'samples': {name: {'load': STORIES[name].load, 'modes': Counter(entry.mode for entry in lines),
                           'probes': [len(probes(lines, size)) for size in MAIN]} for name, lines in data.items()},
    }


# Freeze committed before the first scoring call. No model inputs beyond the two public fields.
FIXTURE = '1cb99dc22c209d0a16014f70c5f60c2768cca08fd7a27599d9275b051bd0a9a0'
ARMS = ('W', 'C', 'T')


def inputs(lines):
    return [dict(speaker=item.speaker, text=item.text) for item in lines]


def geometry(items, lines, shift=0):
    """Strict geometry and an order-insensitive multiset of attributes per position."""
    found = {}
    for item in items:
        values = item['span']
        if len(values) != 3 or any(type(number) is not int for number in values):
            raise ValueError('non-integer or malformed geometry')
        turn, left, right = values
        if not 0 <= turn < len(lines):
            raise ValueError('outside submitted dialogue')
        raw = lines[turn].text.encode('utf-16-le')
        if not 0 <= left < right <= len(raw) // 2:
            raise ValueError('invalid interval')
        raw[2*left:2*right].decode('utf-16-le', errors='strict')
        key = (turn + shift, left, right)
        found.setdefault(key, []).append(digest({k: v for k, v in item.items() if k != 'span'}))
    return {k: sorted(v) for k, v in found.items()}


def query(arm, method, lines):
    from time import perf_counter_ns, process_time_ns
    shift = max(0, len(lines) - HORIZON) if arm == 'T' else 0
    sent = lines[shift:]
    dialogue = inputs(sent)
    cpu = process_time_ns()
    wall = perf_counter_ns()
    try:
        result = method(dialogue)
        elapsed = perf_counter_ns() - wall, process_time_ns() - cpu
        if dialogue != inputs(sent):
            return {}, elapsed, Counter(mutated=1)
        items = result[0] if arm == 'W' else result
        if not isinstance(items, list):
            raise ValueError('unexpected candidate format')
        violations = Counter()
        if arm == 'W' and len(items) > CAP:
            violations['capacity'] += 1
        try:
            snapshot = geometry(items, sent, shift)
        except (LookupError, TypeError, ValueError):
            violations['illegal'] += 1
            return {}, elapsed, violations
        if arm == 'W' and any(t < len(lines) - HORIZON for t, _, _ in snapshot):
            violations['outside'] += 1
        return snapshot, elapsed, violations
    except Exception as error:
        elapsed = perf_counter_ns() - wall, process_time_ns() - cpu
        return {}, elapsed, Counter({'exception:' + type(error).__name__: 1})


def active(snapshot, size):
    return {span for span in snapshot if size - HORIZON <= span[0] < size}


def section(lines, size, snapshot):
    expected = probes(lines, size)
    actual = active(snapshot, size)
    hits = actual & expected
    occupied = {span[0] for span in actual}
    positive = {span[0] for span in expected}
    silent = {t for t in recent(lines, size) if lines[t].mode == 'silent'}
    count = sum(map(len, snapshot.values()))
    last = lines[size - 1].targets
    ceiling = min(CAP, len(expected))
    possible = 10 * ceiling >= 9 * len(expected)
    result = Counter(sections=1, probes=len(expected), hits=len(hits), ceiling=ceiling,
                     feasible_sections=int(possible), feasible_hits=len(hits) * possible,
                     feasible_probes=len(expected) * possible, candidates=count,
                     duplicates=count - len(snapshot), unique_retained=len(actual),
                     outside=sum(len(snapshot[k]) for k in snapshot if k not in actual),
                     positive_turns=len(positive), starved_positive=len(positive - occupied),
                     silent_turns=len(silent), silent_with_candidates=len(silent & occupied),
                     tail_starved=int(size - 1 not in occupied), tail_any=int(bool(hits.intersection(last))),
                     tail_last=int(last[-1] in hits))
    for turn, left, right in expected:
        age = size - 1 - turn
        prefix = lines[turn].text.encode('utf-16-le')[:2 * left].decode('utf-16-le')
        for bucket in ('age_0' if not age else ('age_1_19' if age < 20 else 'age_20_49'),
                       'after_astral' if any(ord(ch) > 65535 for ch in prefix) else 'plain_prefix',
                       'subject_out' if lines[turn].mode == 'subject_out' else 'other_explicit'):
            result[bucket + '_probes'] += 1
            result[bucket + '_hits'] += int((turn, left, right) in hits)
    return result


def edge(lines, size, previous, current):
    # At size n, the old part shared by both retained windows ends at n-2.
    older = {span for span in active(previous, size - 1) if span[0] >= size - HORIZON}
    newer = {span for span in active(current, size) if span[0] < size - 1}
    common = older & newer
    added, removed = newer - older, older - newer
    then, now = ({s[0] for s in spans} for spans in (older, newer))
    changed = {s[0] for s in added | removed}
    truth = {span for span in probes(lines, size) if span[0] < size - 1}
    return Counter(edges=1, active=len(then | now), rewritten=len(changed), vanished=len(then - now),
                   silent_both_positive=len({s[0] for s in truth} - (then | now)),
                   added=len(added), removed=len(removed), common=len(common),
                   attributes_changed=sum(previous[span] != current[span] for span in common),
                   previous_hits=len(truth & older), lost=len(truth & removed))


def percentiles(values):
    from math import ceil
    ordered = sorted(values)
    return {f'p{p}': round(ordered[ceil(len(values) * p / 100) - 1] / 1e6, 4) for p in (50, 95, 99)}


def costs(samples):
    wall, cpu = zip(*samples)
    return dict(n=len(samples), wall_ms=percentiles(wall), cpu_ms=percentiles(cpu),
                calls_per_wall_second=round(len(samples) * 1e9 / max(1, sum(wall)), 3))


def worker(arm):
    from resource import RUSAGE_SELF, getrusage
    if arm == 'W':
        from s90_lanes.predicate.window import predict as method
    else:
        from s90_lanes.predicate.api import predict_consensus_candidates as method
    data = corpus()
    if manifest(data)['sha256'] != FIXTURE:
        raise RuntimeError('input changed')
    names = list(data)
    totals, by_load, by_size, observations = Counter(), {}, {}, {}
    drift, by_edge = Counter(), {}
    timings = {size: [] for size in MAIN}
    failures, checks = Counter(), Counter()

    def run(lines):
        snapshot, elapsed, errors = query(arm, method, lines)
        failures.update(errors)
        checks['calls'] += 1
        return snapshot, elapsed

    _, cold = run(data[names[0]][:MAIN[0]])
    cache = {}
    schedule = [(name, size) for size in MAIN for name in names]
    for repeat in range(3):
        shift = 11 * repeat
        for name, size in schedule[shift:] + schedule[:shift]:
            snapshot, elapsed = run(data[name][:size])
            timings[size].append(elapsed)
            if repeat:
                if snapshot != cache[name, size]:
                    failures['nonidempotent'] += 1
            else:
                cache[name, size] = snapshot

    for name, lines in data.items():
        load = STORIES[name].load
        for size in LENGTHS:
            if size not in MAIN:
                snapshot, _ = run(lines[:size])
                cache[name, size] = snapshot
                if snapshot != run(lines[:size])[0]:
                    failures['nonidempotent'] += 1
        records = {}
        for size in LENGTHS:
            snapshot = cache[name, size]
            record = dict(geometry_sha256=digest(sorted(snapshot)))
            if size in MAIN:
                measured = section(lines, size, snapshot)
                record['quality'] = measured
                totals.update(measured)
                by_load.setdefault(load, Counter()).update(measured)
                by_size.setdefault(size, Counter()).update(measured)
            if size in EDGES:
                measured = edge(lines, size, cache[name, size - 1], snapshot)
                record['drift'] = measured
                drift.update(measured)
                by_edge.setdefault(size, Counter()).update(measured)
            records[size] = record
        observations[name] = records

        if arm == 'W':
            original = set(cache[name, len(lines)])
            offset = len(lines) - HORIZON
            replacement = [Line(entry.speaker, '嗯。', 'silent', ()) for entry in lines[:offset]]
            altered, _ = run(replacement + lines[offset:])
            clipped, _ = run(lines[offset:])
            rebased = {(turn + offset, left, right) for turn, left, right in clipped}
            checks['prefix_tests'] += 1
            checks['prefix_span_delta'] += len(original ^ set(altered))
            checks['clipped_different'] += int(original != rebased)
            checks['clipped_span_delta'] += len(original ^ rebased)
            if original != set(altered):
                failures['prefix_sensitive'] += 1
    return dict(arm=arm, totals=totals, by_load=by_load, by_size=by_size, drift=drift,
                by_edge=by_edge, checks=checks, hard_failures=failures,
                timing={size: costs(samples) for size, samples in timings.items()},
                cold_ms=dict(wall=cold[0] / 1e6, cpu=cold[1] / 1e6),
                peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, observations=observations)


def gates(arms):
    w, c, t = (arms[name] for name in ARMS)
    total = w['totals']

    def ratio(counts, a='hits', b='probes'):
        return counts[a] / counts[b] if counts[b] else float('inf')

    def cost(size, arm):
        return arm['timing'][str(size)]['wall_ms']['p95']

    silent = Counter()
    for size in ('19', '52'):
        silent.update(w['by_edge'][size])
    return dict(
        valid=not any(arm['hard_failures'] for arm in arms.values()),
        feasible=bool(total['feasible_probes']) and ratio(total, 'feasible_hits', 'feasible_probes') >= .90,
        last=ratio(total, 'tail_last', 'sections') >= .90,
        starvation=not total['tail_starved'],
        pooled=ratio(total) >= ratio(t['totals']) - .02,
        per_load=all(ratio(group) >= ratio(t['by_load'][load]) - .05
                     for load, group in w['by_load'].items()),
        rewrite=ratio(w['drift'], 'rewritten', 'active') <= .05,
        relative_rewrite=ratio(w['drift'], 'rewritten', 'active') <= ratio(t['drift'], 'rewritten', 'active') + .02,
        loss=ratio(w['drift'], 'lost', 'previous_hits') <= .05,
        silent_loss=ratio(silent, 'lost', 'previous_hits') <= .01,
        early_wall=all(cost(size, w) <= 1.25 * cost(size, c) for size in (20, 50)),
        late_wall=cost(112, w) <= .8 * cost(112, c) and cost(112, w) <= 1.25 * cost(112, t),
        memory=w['peak_rss_kib'] <= 1.25 * c['peak_rss_kib'])


def audit():
    import os
    import subprocess
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTHONHASHSEED='0')
    arms = {}
    for arm in ARMS:
        command = [sys.executable, '-B', '-m', 'scripts.audit_window83', arm]
        arms[arm] = json.loads(subprocess.check_output(command, cwd=ROOT, env=env))
    results = gates(arms)
    return dict(manifest=manifest(corpus()), arms=arms, gates=results, pass_all=all(results.values()),
                python=sys.version.split()[0], generative_calls=0)


if __name__ == '__main__':
    if sys.argv[1:] and sys.argv[1:] not in ([arm] for arm in ARMS):
        raise SystemExit('usage: python -B -m scripts.audit_window83 [W|C|T]')
    report = worker(sys.argv[1]) if sys.argv[1:] else audit()
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
