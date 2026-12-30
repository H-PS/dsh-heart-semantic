"""LINKS18: frozen, informal last-turn history-link regression. Aggregate output only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import resource
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from s90_integrated import decoder
from s90_integrated.schema import ROLES, utf16_length, validate_span, validate_turns
from s90_lanes.argument import link

REPORTS = ROOT / 'reports/s90-final/v3'
REFERENCE = REPORTS / 'SLOTS16-baseline.json'
FREEZE = REPORTS / 'LINKS18-freeze.json'
ROUTE = 's90-engine'
STAGES = ('predicate', 'argument', 'crossturn', 'joint')


_PROBES = """
speakers 甲我还堵在桥头。|乙小陶替你去排队了。|丙[actor:阿梨]呢？|乙刚[p:进门]。
speakers 甲今晚谁值台？|乙我在后场看灯。|丙[actor:小满]在干什么？|甲在[p:搬]凳子呢。
speakers 甲裁缝把围裙送回来了。|乙我只看见袖套。|丙那[theme:围裙]呢？|甲我[p:洗]了。
speakers 甲二胡手说舞台太滑。|乙那[experiencer:鼓手]还紧张吗？|丙还挺[p:紧张]的。
speakers 甲橙色的是我的杯子。|乙我那只底下有朵花。|丙☕[theme:蓝杯子]谁收的？|乙我[p:收]的。
speakers 甲园丁还在剪枝。|乙[actor:木匠]拿到[theme:图纸]了吗？|丙已经[p:拿到]了。
revision 甲阿简负责装台吧？|乙刚才报错人了，换成[actor:阿绒]了。|乙正在[p:拧]螺丝。
revision 甲得把地毯拿去晒。|乙不对，受潮的是[theme:被套]。|甲我已经[p:晒]了。
revision 甲是副队长摔了？|乙看岔了，其实是[actor:守门员]。|乙自己[p:爬起来]了。
revision 甲我记得你要借滤镜。|乙说反了，要还的是[theme:镜头]。|乙我中午就[p:还]了。
revision 甲快递员把包裹落下了。|乙不是快递员，是[actor:保洁员]。|丙刚回来[p:取]了。
revision 甲闹钟是不是又坏了？|乙上次说错了，走得慢的是[theme:挂钟]。|丙我昨晚[p:修]好了。
topics 甲[actor:小苇]说她在练游泳。|乙小榛也在忙，刚领了画笔。|甲游泳的那个呢？|乙还在[p:热身]。
topics 甲[theme:风筝]的线断了。|乙你那只竹篮也散了吧？|甲先说天上飞的那件。|乙我[p:补]好了。
topics 甲[actor:面包师]在等烤箱降温。|乙街口的花农在等雨停。|丙烘焙那边什么进度？|甲开始[p:揉]面了。
topics 甲[theme:口琴]放在外兜。|乙饭盒呢？|甲在内层。|乙那件乐器你试过没？|甲我[p:试]过了。
topics 甲[experiencer:小谷]第一次上船。|乙阿沙还在站台等车。|甲海上那位感觉如何？|丙有点[p:头晕]。
topics 甲[actor:队医]要去看脚伤。|乙裁判在场边确认比分。|丙伤员那儿谁到了？|甲穿白大褂的那位吗？|丙刚[p:到]。
ambiguous 甲阿屿和小桔从两个门出去的。|乙只看见一个背影，认不清是谁。|乙[p:上车]了。
ambiguous 甲南窗和北窗都开着。|乙只听见一扇窗响，没看清哪扇。|乙[p:关上]了。
ambiguous 甲两只猫分别叫松球和团扇。|乙黑灯瞎火的，我分不清是哪只。|乙又[p:叫]了一声。
ambiguous 甲小葵跟小芹都报了名。|乙名单上只剩一个人，名字糊着。|丙另一个呢？|乙[p:退赛]了。
ambiguous 甲收据和保单都在桌上。|乙刚才我随手拿了一张，没看抬头。|乙我[p:折]起来了。
ambiguous 甲前台说师傅和学徒都在楼上。|乙隔着门听不出是哪个。|乙在[p:唱歌]。
local 甲姑姑想看牡丹。|乙舅舅说月季也不错。|甲妹妹[p:买]了水仙。
local 甲阿苔说要给老周送药。|乙那条消息撤回了。|丙快递员[p:送]了蔬菜。
local 甲小杉说：“我在码头等船。”|乙可别弄混两趟行程。|甲我在车站[p:等]大巴。
local 甲导游领走了黄队。|乙别把红队也算进去。|甲领队没[p:带]蓝队。
empty 甲有个小孩把纸船捞起来了。|乙我还以为是大人呢。|甲嗯嗯。
empty 甲隔壁摊主问铁架还要不要。|乙我让他明早再来。|丙噢……
empty 甲门卫说：“小棠把钥匙交给我了。”|乙可借用本上还空着。|丙我没替任何人签字。|甲门廊的灯还亮着吗？|乙亮着，玻璃也擦过了。|丙地垫要换吗？|甲卷边那块换掉。|乙新垫子有点长。|丙剪掉一截就行。|甲先量下门宽。|乙尺子上少了一段刻度。|丙从中间算吧。|甲还得留个缝。|乙我把尺寸记在背面了。|丙别用借用本啊。|乙用的是废报纸。|甲那就好。|丙说回钥匙的事。|甲门卫刚才认错人了。|乙其实小棠根本没来。|丙哦？
long 甲[actor:阿汀]今晚第一次登台吹笛子。|乙我替她看着外套。|丙北门能寄包吗？|乙只收大件。|甲那我背着相机吧。|丙先别拍，灯还没调好。|甲我去找坐垫。|乙靠墙有一摞。|甲只剩两个了。|丙留一个给老人。|乙走道可别堵了。|甲有两个空座，在第四排。|丙我这边也空着。|乙有人来查票了。|丙手机亮度调高点。|甲我的票在纸上。|乙纸票也能扫。|甲刚才那段鼓点真快。|丙报幕声太轻了。|甲对了，吹笛子的姑娘呢？|乙已经[p:上台]了。
long 甲阳台的[theme:藤椅]掉漆了。|乙要不先挪到屋里？|甲地上还有水。|乙又漏雨吗？|甲不是，浇花洒的。|丙薄荷长得挺旺。|乙可以掐几片泡茶。|甲水壶的盖子找不到了。|丙在冰箱顶上。|乙谁放那么高的？|甲我擦台面时顺手搁的。|丙柜门也该擦了。|乙抹布在水池边。|甲那块是洗碗的。|丙换条旧毛巾吧。|乙我去剪一块。|丙剪刀刚拿去拆箱了。|甲箱子里是什么呀？|乙是两双雨鞋。|丙尺码合适吗？|乙稍微大了点。|甲垫双鞋垫试试。|丙包装先别扔。|乙说回阳台，掉漆的那件家具呢？|甲我[p:搬]进来了。
long 甲听说阿黎要来教织布。|乙更正一下，今天的老师是[actor:阿穗]。|丙桌面够宽不？|甲并两张正好。|乙挪开那盆兰花。|丙窗边阳光太强了吧。|乙挂半幅帘子。|甲梯子在库房。|丙我够得着，不用爬。|乙别踩转椅呀。|甲孩子们什么时候来？|乙十点一刻。|丙点心按人数分好了。|甲有不吃花生的吗？|乙我单独留了米饼。|丙茶水还烫。|甲换成温的吧。|乙门口有人问路。|丙是来听讲座的。|甲讲座在楼下呀。|丙我指了方向。|乙粉笔够写吗？|甲黑板改成白板了。|乙那就用水笔。|丙蓝色那支没墨了。|甲抽屉里有替换芯。|乙图案从简单的开始吧。|丙先教方格纹。|甲棉线绕好了没有？|丙分成了六小捆。|乙我去迎一下客人。|甲教织布的那位到哪儿了？|乙刚[p:下车]。
long 甲管理员说西边的闸门要换。|乙东边的也在响。|丙我刚走过石桥。|甲水位涨了多少？|丙刚过第二级。|乙那条土路别走了。|甲绕一圈要多久？|丙骑车也就七八分钟。|乙路上有落叶，慢点。|甲我推着走。|丙南坡还有人在放羊。|乙小狗没跟去吧？|丙趴在亭子里呢。|甲亭子顶修好了吗？|乙工人还在铺瓦。|丙把长凳盖严实点。|甲带的油布不够宽。|乙我找根绳子系上。|丙风突然小了。|甲天边露了一点蓝。|乙收音机说下午还有雨。|甲先把晾的玉米收回去。|丙箩筐都满了。|乙用麻袋装吧。|甲院子那头有两只空的。|丙底下破了个洞。|乙针线放哪儿了？|甲问问门房。|丙他带了胶带。|乙凑合粘一下也行。|甲中午吃热汤面吗？|丙我想吃饺子。|乙冰柜里有一袋。|甲醋用完了。|丙我去小卖部。|乙顺便问问桥上的事。|甲有人说只修了一边。|丙远远看不清。|乙广播里也没说方向。|丙回到最早那两个闸门，分不清是哪边。|甲已经[p:换]了。
long 甲车队里小砚负责带路。|乙阿泉负责收尾。|甲头盔扣子检查过吗？|丙我这只松了。|乙往里压到底。|丙听到咔嗒一声了。|甲今天不走隧道。|乙那要爬坡了。|丙我先调低座椅。|甲打气筒在后备箱。|乙两个轮子都够硬。|丙水壶灌满没？|甲我装了半壶。|乙补给点有温水。|丙那里能买面包吗？|甲只有香蕉。|乙我分你几块饼干。|丙谢谢，装进侧袋了。|甲前面有一段碎石路。|乙别挤在一块儿。|丙我落后一点。|甲过弯前捏刹车。|乙路边那片花真亮。|丙要不要停下来拍照？|甲下个岔口再停。|乙靠右有个平台。|丙我先找块阴凉地。|甲树下全是蚂蚁。|乙站到栏杆旁吧。|丙能看见湖心的小岛。|甲那是旧码头。|乙远处还有一艘白船。|丙镜头起雾了。|甲擦镜纸给你。|乙合影谁来拍？|丙用定时就行。|甲大家往中间站。|乙后面有人挡住了。|丙再来一次吧。|甲这张挺自然。|乙我回去洗几张。|丙把风景那张也算上。|甲刚有通知进来。|乙是不是改路线了？|甲改成原路返回。|丙带路的还是原来的人吗？|甲不是，临时换班。|乙收尾的也换了？|甲嗯，两位都休息。|丙那现在呢？|甲教练[p:带队]。
"""


@dataclass(frozen=True)
class Probe:
    group: str
    turns: tuple[tuple[str, str], ...]
    predicates: frozenset
    links: frozenset

    def inputs(self):
        return [{'speaker': speaker, 'text': text} for speaker, text in self.turns]


def parse(line):
    group, raw = line.split(' ', 1)
    parts = raw.split('|')
    turns, predicates, roles = [], [], []
    for index, part in enumerate(parts):
        text, cursor = '', 1
        for match in re.finditer(r'\[([a-z]+):([^\[\]]+)\]', part):
            label, word = match.groups()
            text += part[cursor:match.start()]
            start = utf16_length(text)
            text += word
            span = (index, start, utf16_length(text))
            if label == 'p' and index == len(parts) - 1:
                predicates.append(span)
            elif label in ROLES and index < len(parts) - 1:
                roles.append((label, span))
            else:
                raise ValueError('misplaced annotation')
            cursor = match.end()
        text += part[cursor:]
        if '[' in text or ']' in text or part[0] not in '甲乙丙':
            raise ValueError('invalid probe')
        turns.append((part[0], text))
    if len(predicates) != int(group != 'empty') or (roles and not predicates):
        raise ValueError('invalid final turn')
    probe = Probe(group, tuple(turns), frozenset(predicates),
                  frozenset((predicates[0], role, span) for role, span in roles))
    clean = validate_turns(probe.inputs())
    for span in predicates + [span for _, span in roles]:
        validate_span(span, clean)
    return probe


def probes():
    rows = tuple(parse(line) for line in _PROBES.strip().splitlines())
    if len({row.turns for row in rows}) != len(rows):
        raise ValueError('duplicate dialogue')
    return rows


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_weights(path):
    if path.suffix != '.json' or not path.is_file():
        raise ValueError('expected a local role weights JSON file')
    data = path.read_bytes()
    weights = json.loads(data)
    if not isinstance(weights, dict) or set(weights) != {'local', 'history'}:
        raise ValueError('invalid heads')
    for head in weights.values():
        if (not isinstance(head, dict) or 'bias' not in head or
                any(type(value) not in (float, int) or not math.isfinite(value)
                    for value in head.values())):
            raise ValueError('invalid coefficients')
    return weights, sha256(data).hexdigest(), len(data)


def verify_freeze():
    frozen = json.loads(FREEZE.read_bytes())
    if (frozen['evaluator_sha256'] != digest(__file__) or
            frozen['corpus_sha256'] != sha256(_PROBES.encode()).hexdigest()):
        raise ValueError('evaluator drift')
    baseline = load_weights(REFERENCE)
    rows = probes()
    if frozen['baseline_sha256'] != baseline[1] or frozen['scenarios'] != len(rows):
        raise ValueError('baseline or corpus drift')
    return rows, baseline


def predict(turns):
    result = decoder.decode_dialogue(turns, route=ROUTE)
    diag = result['diagnostics']
    if (diag.get('route') != ROUTE or diag.get('mode') != 'primary' or
            diag.get('route_mode') != 'candidate' or diag.get('selected') != 'candidate' or
            diag.get('role_decoder') != 'rank:role-v3' or
            any(diag.get('stages', {}).get(stage) != 'RUN' for stage in STAGES) or
            any(diag.get(key) for key in ('errors', 'missing_modules', 'input_mutations'))):
        raise RuntimeError('candidate route degraded')
    return result


@dataclass(frozen=True)
class Output:
    candidates: frozenset
    offered: frozenset
    predicates: frozenset
    links: frozenset


def extract(result, last):
    def final(items):
        return [item for item in items if item['predicate'][0] == last]

    events = final(result['events'])
    return Output(
        frozenset(tuple(item['predicate']) for item in final(result['candidates'])),
        frozenset((tuple(arg['predicate']), arg['role'], tuple(arg['span']))
                  for arg in final(result['argument_candidates']) if arg['span'][0] < last),
        frozenset(tuple(event['predicate']) for event in events),
        frozenset((tuple(event['predicate']), arg['role'], tuple(arg['span']))
                  for event in events for arg in event['arguments'] if arg['span'][0] < last),
    )


def ratio(numerator, denominator):
    return round(numerator / denominator, 5) if denominator else None


def prf(hits, emitted, expected):
    return {'tp': hits, 'fp': emitted - hits, 'fn': expected - hits,
            'p': ratio(hits, emitted), 'r': ratio(hits, expected),
            'f1': ratio(2 * hits, emitted + expected)}


def score(rows, outputs):
    counts = Counter()
    competition = Counter(dict.fromkeys(('attainable_with_rival', 'won', 'rival_selected',
                                          'neither_selected', 'negative_offered', 'negative_bound'), 0))
    misses = Counter(dict.fromkeys(('no_predicate_proposal', 'predicate_rejected',
                                    'no_offered_link', 'offered_not_selected'), 0))
    errors = Counter(dict.fromkeys(('off_target_predicate', 'negative_attachment',
                                    'wrong_span', 'extra_role'), 0))
    roles = defaultdict(Counter)
    groups = defaultdict(Counter)
    lengths = defaultdict(Counter)
    for row, output in zip(rows, outputs, strict=True):
        truth, links = row.links, output.links
        target = row.predicates
        exact = target == output.predicates
        wrong = links - truth
        totals = Counter(n=1, positive=int(bool(truth)), negative=int(not truth),
                         expected=len(truth), emitted=len(links), hit=len(links & truth),
                         offered_hit=len(output.offered & truth), offered=len(output.offered),
                         target=len(target), pred=len(output.predicates),
                         pred_hit=len(output.predicates & target), candidates=len(output.candidates),
                         candidate_hit=len(output.candidates & target),
                         exact=int(exact and truth == links), wrong_cases=int(bool(wrong)),
                         positive_blank=int(bool(truth) and not links),
                         positive_exact=int(bool(truth) and exact and truth == links),
                         negative_bad=int(not truth and bool(links)),
                         negative_exact=int(not truth and exact and not links),
                         negative_visible=int(not truth and bool(target & output.predicates)),
                         negative_visible_bad=int(not truth and bool(target & output.predicates) and bool(links)))
        counts.update(totals)
        groups[row.group].update(totals)
        lengths['long' if len(row.turns) > 20 else 'short'].update(totals)
        if not truth and any(predicate in target & output.predicates for predicate, _, _ in output.offered):
            competition['negative_offered'] += 1
            competition['negative_bound'] += int(any(predicate in target for predicate, _, _ in links))
        for triple in truth & output.offered:
            rivals = {other for other in output.offered - truth if other[:2] == triple[:2]}
            if rivals and triple[0] in output.predicates:
                competition['attainable_with_rival'] += 1
                if triple in links:
                    competition['won'] += 1
                elif rivals & links:
                    competition['rival_selected'] += 1
                else:
                    competition['neither_selected'] += 1
        for key, triples in (('expected', truth), ('emitted', links), ('hit', links & truth)):
            for _, role, _ in triples:
                roles[role][key] += 1
        for triple in truth - links:
            if triple[0] not in output.candidates:
                misses['no_predicate_proposal'] += 1
            elif triple[0] not in output.predicates:
                misses['predicate_rejected'] += 1
            elif triple not in output.offered:
                misses['no_offered_link'] += 1
            else:
                misses['offered_not_selected'] += 1
        for predicate, role, _ in wrong:
            if predicate not in target:
                errors['off_target_predicate'] += 1
            elif not truth:
                errors['negative_attachment'] += 1
            elif any(label == role for _, label, _ in truth):
                errors['wrong_span'] += 1
            else:
                errors['extra_role'] += 1

    def history(item):
        return prf(item['hit'], item['emitted'], item['expected'])

    def breakdown(buckets):
        return {name: dict(history(item), n=item['n'], negative=item['negative'],
                           negative_bad=item['negative_bad'], exact=item['exact'])
                for name, item in sorted(buckets.items())}

    return {
        'cases': {key: counts[key] for key in ('n', 'positive', 'negative', 'positive_blank',
                  'positive_exact', 'negative_bad', 'negative_exact', 'negative_visible',
                  'negative_visible_bad', 'wrong_cases', 'exact')},
        'history': history(counts), 'wrong_per_emitted': ratio(sum(errors.values()), counts['emitted']),
        'negative_bad_rate': ratio(counts['negative_bad'], counts['negative']),
        'predicate': prf(counts['pred_hit'], counts['pred'], counts['target']),
        'proposal': prf(counts['candidate_hit'], counts['candidates'], counts['target']),
        'proposal_width': ratio(counts['candidates'], counts['n']),
        'history_pool': prf(counts['offered_hit'], counts['offered'], counts['expected']),
        'misses': dict(misses), 'errors': dict(errors), 'competition': dict(competition),
        'by_role': {name: history(item) for name, item in sorted(roles.items())},
        'by_group': breakdown(groups), 'by_history_length': breakdown(lengths),
    }


def compare(rows, before, after):
    changes = Counter()
    for row, left, right in zip(rows, before, after, strict=True):
        added = right.links - left.links
        removed = left.links - right.links
        changes.update(changed_predicates=int(left.predicates != right.predicates),
                       changed_links=int(left.links != right.links),
                       gained_hits=len(added & row.links), lost_hits=len(removed & row.links),
                       added_errors=len(added - row.links), removed_errors=len(removed - row.links))
    return dict(changes)


def latency(samples):
    ordered = sorted(samples)
    return {f'p{percentile}': round(ordered[math.ceil(len(samples) * percentile / 100) - 1], 3)
            for percentile in (50, 95, 99)}


def run(rows, artifact, *, override):
    weights, fingerprint, size = artifact
    original = link.coefficients

    def substitute(name):
        return weights if name == 'role_rank' else original(name)

    outputs, wall, cpu = [], [], []
    versions = set()
    with patch.object(link, 'coefficients', side_effect=substitute) if override else nullcontext() as mocked:
        for row in rows:
            turns = row.inputs()
            start, cpu_start = time.perf_counter_ns(), time.process_time_ns()
            result = predict(turns)
            cpu.append((time.process_time_ns() - cpu_start) / 1e6)
            wall.append((time.perf_counter_ns() - start) / 1e6)
            versions.add(result['engine_version'])
            outputs.append(extract(result, len(turns) - 1))
        if override and sum(call.args == ('role_rank',) for call in mocked.call_args_list) != len(rows):
            raise RuntimeError('role override was not consistently used')
    if len(versions) != 1:
        raise RuntimeError('engine version drift')
    lengths = defaultdict(list)
    for row, duration in zip(rows, wall, strict=True):
        lengths['long' if len(row.turns) > 20 else 'short'].append(duration)
    report = dict(engine=versions.pop(), role_sha256=fingerprint, role_bytes=size, patched=override,
                  calls=len(rows), first_ms=round(wall[0], 3), wall_ms=latency(wall),
                  wall_by_length_ms={key: latency(values) for key, values in lengths.items()},
                  cpu_ms=latency(cpu), peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  metrics=score(rows, outputs))
    return report, outputs


def evaluate(role_weights=None):
    rows, baseline = verify_freeze()
    current_path = ROOT / 's90_lanes/role_rank.json'
    current = load_weights(current_path)
    if current[0] != link.coefficients('role_rank'):
        raise RuntimeError('runtime coefficients drift')
    same = baseline[0] == current[0]
    comparison = load_weights(role_weights) if role_weights else None
    report = dict(status='informal_regression', route=ROUTE, mode='candidate',
                  evaluator_sha256=digest(__file__), current_sha256=current[1],
                  baseline_matches_current=same, history_min_max=[min(len(row.turns) - 1 for row in rows),
                                                                 max(len(row.turns) - 1 for row in rows)])
    report['baseline'], first = run(rows, baseline, override=not same)
    if not same:
        report['current'], active = run(rows, current, override=False)
        report['current_vs_baseline'] = compare(rows, first, active)
    if comparison:
        report['comparison'], second = run(rows, comparison, override=True)
        report['comparison_vs_baseline'] = compare(rows, first, second)
    if digest(current_path) != current[1]:
        raise RuntimeError('current weights changed during evaluation')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role-weights', type=Path, help='additional local two-head JSON for a paired run')
    args = parser.parse_args()
    try:
        report = evaluate(args.role_weights)
    except Exception as error:
        parser.exit(1, f'LINKS18 aborted ({type(error).__name__}); no scores published.\n')
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
