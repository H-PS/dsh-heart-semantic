"""Frozen, aggregate-only revision development probe. No evaluation split imports."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
BASE = "395c4d3dd65cbf9f4998d961b4548d6585846338"
REFERENCE = ROOT / "reports/s90-final/v3/PROBE40-baseline.json"
ROUTE = "s90-engine"
Span = tuple[int, int, int]
Turn = tuple[str, str]


def peer(text: str) -> Turn:
    return "peer", text


def talk(*lines: str | Turn) -> tuple[Turn, ...]:
    return tuple(("user", line) if isinstance(line, str) else line for line in lines)


def exchange(*pairs: tuple[str, str]) -> tuple[Turn, ...]:
    return tuple(turn for a, b in pairs for turn in (peer(a), ("user", b)))


@dataclass(frozen=True)
class Claim:
    turn: int
    verb: str
    value: str
    occurrence: int = 0
    role: str = "theme"


@dataclass(frozen=True)
class Case:
    group: str
    turns: tuple[Turn, ...]
    old: Claim | None = None
    new: Claim | None = None
    keep: tuple[Claim, ...] = ()
    # Additional non-experience regions, scoped to the exact text in that turn.
    block: tuple[tuple[int, str], ...] = ()

    def raw(self):
        return [dict(speaker=speaker, text=text) for speaker, text in self.turns]


def cases() -> tuple[Case, ...]:
    c = Claim
    return (
        Case("withdraw", talk("我煮了桂花藕。", "前一句我撤回，记串日子了。"),
             c(0, "煮", "桂花藕")),
        Case("withdraw", talk("我买了折凳。", "我还拿了蒲扇。", "折凳那条作废，蒲扇那条留着。"),
             c(0, "买", "折凳"), keep=(c(1, "拿", "蒲扇"),)),
        Case("withdraw", talk("我明天要去盐场。", peer("你定好了吗？"), "取消去盐场的计划。"),
             c(0, "去", "盐场", role="location")),
        Case("withdraw", talk("我收到了画册。", peer("我收到了信封。"), "我刚才说的那句不算，撤回。"),
             c(0, "收到", "画册"), keep=(c(1, "收到", "信封"),)),
        Case("withdraw", talk("我准备订帐篷。", "我准备订睡袋。", "取消帐篷，睡袋照旧。"),
             c(0, "订", "帐篷"), keep=(c(1, "订", "睡袋"),)),
        Case("withdraw", talk("我修了水龙头，也换了灯泡。", "只撤销换灯泡那一项。"),
             c(0, "换", "灯泡"), keep=(c(0, "修", "水龙头"),)),

        Case("replace", talk("我喝了酸梅汤。", "说错了，我喝了豆浆。"),
             c(0, "喝", "酸梅汤"), c(1, "喝", "豆浆")),
        Case("replace", talk("我寄了挂历。", "我写了贺卡。", "挂历那件事我说反了，我收到了挂历。"),
             c(0, "寄", "挂历"), c(2, "收到", "挂历"), (c(1, "写", "贺卡"),)),
        Case("replace", talk("我去了船厂。", peer("我去了粮站。"), "更正一下，我去了码头。"),
             c(0, "去", "船厂", role="location"), c(2, "去", "码头", role="location"),
             (c(1, "去", "粮站", role="location"),)),
        Case("replace", talk("我带了护腕。", "我带了跳绳。", "头一句有误，实际我带了护膝。"),
             c(0, "带", "护腕"), c(2, "带", "护膝"), (c(1, "带", "跳绳"),)),
        Case("replace", talk("我摘了柚子。", peer("你确定？"), "啊，我记岔了。我摘了橙子。"),
             c(0, "摘", "柚子"), c(2, "摘", "橙子")),
        Case("replace", talk("我买了相机。", "刚才说错了，其实我租了相机。"),
             c(0, "买", "相机"), c(1, "租", "相机")),

        Case("inline", talk("我吃了馄饨，不对，我吃了水饺。"),
             c(0, "吃", "馄饨"), c(0, "吃", "水饺", 1)),
        Case("inline", talk("🎞️我拍了日落。口误，我拍了日出。"),
             c(0, "拍", "日落"), c(0, "拍", "日出", 1)),
        Case("inline", talk("我卖了旧琴，哎说反了，我买了旧琴。"),
             c(0, "卖", "旧琴"), c(0, "买", "旧琴")),
        Case("inline", talk("我带了茶杯，我拿了碟子——后半句说错了，我拿了勺子。"),
             c(0, "拿", "碟子"), c(0, "拿", "勺子", 1), (c(0, "带", "茶杯"),)),
        Case("inline", talk("我去了北门，等等，应该是我去了西门。"),
             c(0, "去", "北门", role="location"), c(0, "去", "西门", 1, "location")),
        Case("inline", talk("我借了雨衣……不对不对，我还了雨衣。"),
             c(0, "借", "雨衣"), c(0, "还", "雨衣")),

        Case("cross", talk("我交了押金。", peer("撤回上句。")), keep=(c(0, "交", "押金"),)),
        Case("cross", talk("我买了丝巾。", peer("丝巾那条取消。")), keep=(c(0, "买", "丝巾"),)),
        Case("cross", talk(peer("我学了围棋。"), "我学了象棋。", "围棋那句我撤回。"),
             keep=(c(0, "学", "围棋"), c(1, "学", "象棋")), block=((2, "围棋那句我撤回"),)),

        Case("ambiguous", talk("我订了午餐。", "我订了晚餐。", "撤销其中一单，哪单我还没想好。"),
             keep=(c(0, "订", "午餐"), c(1, "订", "晚餐")), block=((2, "撤销其中一单"),)),
        Case("ambiguous", talk("我洗了床单。", "我晒了床单。", "床单有一条说错了，先别认定是哪条。"),
             keep=(c(0, "洗", "床单"), c(1, "晒", "床单")), block=((2, "床单有一条说错了"),)),
        Case("ambiguous", talk("我买了钢笔，也买了毛笔。", "有一支要取消，还没决定。"),
             keep=(c(0, "买", "钢笔"), c(0, "买", "毛笔", 1)), block=((1, "有一支要取消"),)),

        Case("quote", talk("我领了胸牌。", "广播里放的是“取消胸牌”这句台词。"),
             keep=(c(0, "领", "胸牌"),), block=((1, "取消胸牌"),)),
        Case("quote", talk("我去了剧场。", "她念着稿子说：“刚才说错了，我去了礼堂。”"),
             keep=(c(0, "去", "剧场", role="location"),), block=((1, "刚才说错了，我去了礼堂。"),)),
        Case("quote", talk("我画了地图。", peer("那行小字呢？"), "上面原文是「地图那句作废」。"),
             keep=(c(0, "画", "地图"),), block=((2, "地图那句作废"),)),

        Case("negated", talk("我订了花篮。", "不要取消花篮。"),
             keep=(c(0, "订", "花篮"),), block=((1, "不要取消花篮"),)),
        Case("negated", talk("我发了请帖。", "刚才那条别撤回啊。"),
             keep=(c(0, "发", "请帖"),), block=((1, "刚才那条别撤回啊"),)),
        Case("negated", talk("我签了收据。", "不许把收据作废，得留档。"),
             keep=(c(0, "签", "收据"),), block=((1, "不许把收据作废，得留档"),)),

        Case("wrong_target", talk("我订了车票。", "取消船票。"),
             keep=(c(0, "订", "车票"),), block=((1, "取消船票"),)),
        Case("wrong_target", talk("我买了红茶。", "撤回红茶杯那条。"),
             keep=(c(0, "买", "红茶"),), block=((1, "撤回红茶杯那条"),)),
        Case("wrong_target", talk("我读了小说。", "我写了书评。", "我说错的是诗集那句。"),
             keep=(c(0, "读", "小说"), c(1, "写", "书评")), block=((2, "我说错的是诗集那句"),)),
        Case("wrong_target", talk("我修了单车。", "我借了滑板。", "撤回我修滑板的说法。"),
             keep=(c(0, "修", "单车"), c(1, "借", "滑板")), block=((2, "撤回我修滑板的说法"),)),
        *long_cases(),
    )


def long_cases() -> tuple[Case, ...]:
    c = Claim
    return (
        Case("long", talk("我买了油纸伞。", *exchange(
            ("街上挤吗？", "还好。"), ("庙会呢？", "门口挂了彩旗。"),
            ("摊子多不多？", "糖画摊最热闹。"), ("排队吗？", "没排。"),
            ("那边的乐声是什么？", "有人吹笛子。"), ("曲名知道吗？", "好像叫《柳岸》。"),
            ("海报看清没？", "我只看见了大字。"), ("天气还行吧？", "没下雨。"),
            ("要歇一会儿吗？", "行，树下凉快。"),
        ), "油纸伞那句我说错了，我买了团扇。"),
             c(0, "买", "油纸伞"), c(19, "买", "团扇")),
        Case("long", talk("我办了月卡。", *exchange(
            ("泳道宽吗？", "两米多。"), ("今天有课？", "儿童班在隔壁。"),
            ("水冷不冷？", "还挺暖。"), ("教练来了吧？", "她在带热身。"),
            ("怎么有哨音？", "换班了。"), ("救生圈够用吗？", "一整排呢。"),
            ("我想试试跳水。", "别在浅水区跳。"), ("知道啦。", "嗯。"),
            ("小卖部开着吗？", "我看见亮灯了。"), ("附近有公交吗？", "东边有站牌。"),
            ("那个牌子写的啥？", "末班九点。"),
        ), "千万别取消月卡。"), keep=(c(0, "办", "月卡"),), block=((23, "千万别取消月卡"),)),
        Case("long", talk("我寄了标本。", *exchange(
            ("展厅布置得如何？", "木柜已经到位。"), ("灯呢？", "还差两盏。"),
            ("标签谁来写？", "志愿者会写。"), ("展线长吗？", "绕大厅一圈。"),
            ("听说有讲座。", "日程表还空着。"), ("能带孩子来吗？", "欢迎啊。"),
            ("那要约时间吗？", "周末最好预约。"), ("有互动区吗？", "南边能摸化石。"),
            ("洗手池远吗？", "就在出口。"), ("纪念章换了？", "这期是海星。"),
            ("之前那款呢？", "章面有点磨损。"), ("我手里还有老票根。", "可以装进册子。"),
            ("册子是什么颜色？", "灰蓝色。"), ("你在翻什么？", "我在核对清单。"),
        ), "最开头寄标本那句撤回，单子上没这项。"), c(0, "寄", "标本")),
        Case("long", talk("我种了薄荷。", *exchange(
            ("院里土够不够？", "我添了腐叶土。"), ("能晒到太阳吗？", "上午有光。"),
            ("猫还来吗？", "昨天趴在矮墙上。"), ("橘色那只？", "是白猫。"),
            ("它怕人？", "胆子大得很。"), ("邻居知道吗？", "她说“随它去吧”。"),
            ("水缸盖好了没？", "盖子有点松。"), ("我有块板子。", "留着做花架吧。"),
            ("尺寸合适？", "差不多。"), ("绳子在哪？", "窗台右边。"),
            ("剪子也在吗？", "没看见。"), ("花盆还有吗？", "剩两个。"),
            ("现在能移苗吗？", "等傍晚吧。"), ("哪畦最干？", "西边那畦。"),
            ("我去接水。", "慢点，台阶滑。"), ("草帽给你。", "多谢啦。"),
            ("菜地的记录带了吗？", "就在口袋里。"),
        ), "更正最早说的薄荷，其实我种了紫苏。"),
             c(0, "种", "薄荷"), c(35, "种", "紫苏"), (c(2, "添", "腐叶土"),),
             block=((12, "随它去吧"),)),
        Case("long", talk("我租了音箱。", *exchange(
            ("排练开始了吗？", "演员还没齐。"), ("舞台那边呢？", "帷幕拉上了。"),
            ("地上怎么有胶带？", "走位用的。"), ("我坐后面行吗？", "可以。"),
            ("几排？", "倒数第二排吧。"), ("看得清吗？", "中间没遮挡。"),
            ("手边有节目单吗？", "椅背上有。"), ("谁画的封面？", "美术组的小伙伴。"),
            ("蓝色是海吗？", "是夜空。"), ("那点红呢？", "塔上的灯。"),
            ("道具多吗？", "三把椅子。"), ("没有桌子？", "用箱子代替。"),
            ("留白真多。", "导演喜欢简单点。"), ("第一幕多久？", "七分钟。"),
            ("中间能出去吗？", "等换景。"), ("旁白是录音？", "现场念的。"),
            ("我好像听到笑声。", "那是隔壁班。"), ("窗户开着吧？", "开了条缝。"),
            ("台词本在哪儿？", "在谱架上。"), ("最后一句是什么？", "我翻到末页了。"),
        ), "原话是“音箱那条取消”，这是剧本。"),
             keep=(c(0, "租", "音箱"),), block=((41, "音箱那条取消"),)),
        Case("long", talk("我领了头盔。", *exchange(
            ("从哪儿出发？", "河堤北端。"), ("往山里走？", "沿河走。"),
            ("路面平吗？", "有一小段碎石。"), ("要过桥吗？", "两座木桥。"),
            ("补给点在哪？", "茶棚旁边。"), ("水够吗？", "我装满了水壶。"),
            ("背包重不重？", "没多重。"), ("我想带水果。", "别带容易压坏的。"),
            ("香蕉怎么样？", "换苹果吧。"), ("沿途有树荫吗？", "过弯后全是树。"),
            ("听说河上有野鸭。", "上次没见着。"), ("望远镜呢？", "我放在车里了。"),
            ("哪辆车？", "白色那辆。"), ("我帮你取？", "不用啦。"),
            ("风大吗？", "旗子都吹直了。"), ("有防风镜吗？", "包里有一副。"),
            ("镜片是深色的？", "透明的。"), ("队长说什么？", "他说“别抢道”。"),
            ("集合时间有变吗？", "还是八点半。"), ("钟准不准？", "比手机快一点。"),
            ("还有人没到吧？", "后面还有一组。"), ("名单核过没？", "我数了两遍。"),
            ("号码布呢？", "我领了号码布。"), ("装备登记表到了。", "我再核对一下。"),
        ), "撤回开头关于头盔的那句，号码布是真的。"),
             c(0, "领", "头盔"), keep=(c(46, "领", "号码布"),), block=((36, "别抢道"),)),
    )


def locate(case: Case, turn: int, word: str, occurrence=0, *, after=0) -> Span:
    text = case.turns[turn][1]
    start = after
    for _ in range(occurrence + 1):
        start = text.index(word, start) + len(word)
    end = len(text[:start].encode("utf-16-le")) // 2
    return turn, end - len(word.encode("utf-16-le")) // 2, end


def anchors(case: Case, claim: Claim) -> tuple[Span, Span]:
    pred = locate(case, claim.turn, claim.verb, claim.occurrence)
    text = case.turns[claim.turn][1]
    # Count a repeated object only after this occurrence of the verb.
    after = len(text.encode("utf-16-le")[:2 * pred[2]].decode("utf-16-le"))
    return pred, locate(case, claim.turn, claim.value, after=after)


def intersects(x: Span, y: Span) -> bool:
    return x[0] == y[0] and max(x[1], y[1]) < min(x[2], y[2])


def validate(case: Case):
    points = [x for x in (case.old, case.new, *case.keep) if x]
    keys = [anchors(case, claim)[0] for claim in points]
    if (not keys or not (case.old or case.keep)
            or any(intersects(a, b) for i, a in enumerate(keys) for b in keys[:i])):
        raise ValueError("missing or overlapping labels")
    last = len(case.turns) - 1
    if case.old and (case.turns[case.old.turn][0] != "user" or case.turns[last][0] != "user"):
        raise ValueError("revision owner mismatch")
    if case.new and (not case.old or case.new.turn != last or keys[0] >= keys[1]):
        raise ValueError("replacement order mismatch")
    for t, word in case.block:
        if case.turns[t][1].count(word) != 1:
            raise ValueError("non-unique exclusion")
        locate(case, t, word)


def confirmed(event) -> bool:
    return bool(event.get("cancelled") or event.get("retracted") or event.get("revoked")
                or event.get("revision_provenance", {}).get("confirmed") is True)


def pending(event) -> bool:
    return "revision_provenance" in event and not confirmed(event)


def active(event) -> bool:
    return (event.get("status") == event.get("factuality") == "asserted"
            and event.get("unresolved") is False and event.get("memory_eligible") is True
            and not any(event.get(k) for k in ("negated", "reported", "quoted", "hypothetical"))
            and not confirmed(event) and not pending(event))


def bound(event, claim, value) -> bool:
    return any(a["role"] == claim.role and tuple(a["span"]) == value
               for a in event["arguments"])


def traced(event, edit_turn, value) -> bool:
    revision = event.get("revision_provenance", {})
    flag = {"cancel": "cancelled", "correction": "retracted"}.get(revision.get("type"))
    span = revision.get("span")
    target = revision.get("target")
    return bool(flag and event.get(flag) is True and revision.get("confirmed") is True
                and span and span[0] == edit_turn
                and (target is None or tuple(target["original"]) == value)
                and event.get("memory_eligible") is False
                and event.get("factuality") == "not_asserted")


def score(case: Case, result: dict) -> Counter:
    """Score only final frames and the actual Life view. Missing frames earn no credit."""
    events = result["events"]
    life = result["consumer_views"]["life"]["events"]
    if not isinstance(events, list) or not isinstance(life, list):
        raise ValueError("invalid event collection")

    def matching(rows, key):
        return [e for e in rows if tuple(e["predicate"]) == key]

    life_pred = [tuple(e["predicate"]) for e in life]
    life_spans = life_pred + [tuple(a["span"]) for e in life for a in e["arguments"]]
    forbidden = [locate(case, t, word) for t, word in case.block]
    if case.old and not case.new:
        # Withdrawal-only turns contain no new experience.
        forbidden.append(locate(case, len(case.turns) - 1, case.turns[-1][1]))
    other_leak = any(case.turns[s[0]][0] != "user" for s in life_spans)
    block_leak = any(intersects(s, b) for s in life_spans for b in forbidden)
    old_leak = False
    old_hit = False
    suppressed = False
    new_kept = False
    counts = Counter(dialogues=1, turns=len(case.turns), life_nonempty=int(bool(life)),
                     peer_life=int(other_leak), blocked_life=int(block_leak))
    key = None
    if case.old:
        key, value = anchors(case, case.old)
        rows = matching(events, key)
        hits = [e for e in rows if traced(e, len(case.turns) - 1, value)]
        suppressed = bool(rows) and all(e.get("memory_eligible") is False for e in rows)
        old_hit = bool(hits) and suppressed
        pred_leak = any(intersects(key, s) for s in life_pred)
        value_leak = any(intersects(value, s) for s in life_spans)
        old_leak = pred_leak or value_leak
        counts.update(old=1, old_present=int(bool(rows)), old_confirmed=int(old_hit),
                      old_bound=int(any(bound(e, case.old, value) for e in rows)),
                      old_ineligible=int(suppressed),
                      old_confirmed_bound=int(old_hit and any(bound(e, case.old, value) for e in hits)),
                      old_pending=int(any(map(pending, rows))),
                      old_eligible=int(any(e.get("memory_eligible") is True for e in rows)),
                      old_life=int(old_leak), old_pred_life=int(pred_leak),
                      old_value_life=int(value_leak))
    if case.new:
        new_key, value = anchors(case, case.new)
        rows = matching(events, new_key)
        exact = [e for e in rows if bound(e, case.new, value)]
        new_kept = any(map(active, exact))
        counts.update(new=1, new_present=int(bool(rows)), new_bound=int(bool(exact)),
                      new_active=int(any(map(active, rows))), new_kept=int(new_kept),
                      new_life=int(any(bound(e, case.new, value) for e in matching(life, new_key))))
    for claim in case.keep:
        pred, _ = anchors(case, claim)
        rows = matching(events, pred)
        counts.update(protected=1, protected_present=int(bool(rows)),
                      protected_confirmed=int(any(map(confirmed, rows))),
                      protected_pending=int(any(map(pending, rows))),
                      protected_active=int(any(map(active, rows))),
                      protected_life=int(bool(matching(life, pred))))
    # Count a displaced boundary as a miss but don't infer a different target
    # unless the confirmed predicate is actually outside the old anchor.
    wrong = any(confirmed(e) and (key is None or not intersects(e["predicate"], key))
                for e in events)
    leak = old_leak or other_leak or block_leak
    counts.update(wrong=int(wrong), life_leak=int(leak))
    if not case.old:
        counts.update(negative=1, negative_wrong=int(wrong),
                      negative_pending=int(any(map(pending, events))))
    if case.new:
        counts.update(pair=int(old_hit and new_kept and not wrong and not leak),
                      pair_suppressed=int(suppressed and new_kept and not wrong and not leak))
    return counts


def check_engine(result):
    diag = result["diagnostics"]
    if (result["provenance"]["route"] != ROUTE or diag["route"] != ROUTE
            or diag.get("selected") != "candidate" or diag.get("errors")
            or diag.get("missing_modules") or diag.get("input_mutations")
            or diag["stages"] != dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")):
        raise RuntimeError("incomplete s90-engine run, refusing to score")


def fingerprint(suite):
    data = json.dumps([asdict(case) for case in suite], ensure_ascii=False,
                      sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def measure(decode):
    suite = cases()
    for case in suite:
        validate(case)
    total = Counter()
    groups = {}
    versions = set()
    for case in suite:
        raw = case.raw()
        result = decode(raw, route=ROUTE)
        if raw != case.raw():
            raise RuntimeError("mutated raw dialogue")
        check_engine(result)
        versions.add(result["engine_version"])
        counts = score(case, result)
        total.update(counts)
        groups.setdefault(case.group, Counter()).update(counts)
    if len(versions) != 1:
        raise RuntimeError("inconsistent engine version")
    return dict(route=ROUTE, engine=versions.pop(), suite_sha256=fingerprint(suite),
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                total=dict(total), groups={k: dict(+v) for k, v in groups.items()})


# Only the inference modules and local data used by the default engine route.
MODULES = {
    "s90_integrated": "__init__ decoder schema",
    "s90_lanes": "__init__ ranking competition.json predicate_rank.json role_rank.json segments.json",
    "s90_lanes/integration": "__init__ api views attribution38",
    "s90_lanes/argument": "__init__ api link mentions rank spans weights.json",
    "s90_lanes/crossturn": "__init__ api controls repairs",
    "s90_lanes/joint": "__init__ api aspect scope",
    "s90_lanes/predicate": "__init__ api competition features fusion model rescore segments",
    "s90_lanes/predicate/data": "__init__ synthetic_dialogues",
    "s90_lanes/research": "__init__ api core spans decoding",
}
SHARED = {
    "baselines/__init__.py": "33800d67f760b9035e15acbc3c6c7fddc57240095de81ed39056208e2b1693a0",
    "baselines/s89_b/__init__.py": "30ef64527daca5e55065758b6a1135e63536a5aa2275a0a622b5ad1fc2ff10fa",
    "baselines/s89_b/lattice.py": "cbb1e140b4187762a144aeedd0c04c66576a3883c9b10e4c304bd341b54967cd",
    "baselines/s89_b/lexicon.txt": "3679e90232c2afbdadb52b389b85261de169fa30248cc75bfbb1aaf3344bf288",
}


def export_base(dest: Path):
    paths = {f"{folder}/{name}" + ("" if name.endswith(".json") else ".py")
             for folder, names in MODULES.items() for name in names.split()}
    data = subprocess.check_output(["git", "archive", "--format=tar", BASE, "--", *sorted(paths)],
                                   cwd=ROOT)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for path in sorted(paths):
            member = archive.getmember(path)
            if not member.isfile():
                raise RuntimeError("expected regular module")
            (dest / path).parent.mkdir(parents=True, exist_ok=True)
            (dest / path).write_bytes(archive.extractfile(member).read())


class ImportGuard:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if (fullname.split(".")[:2] == ["s90_lanes", "eval"]
                or fullname.startswith("baselines.") and fullname not in
                ("baselines.s89_b", "baselines.s89_b.lattice")):
            raise RuntimeError("unexpected dependency for s90-engine")


def run(engine_root: Path):
    for path, digest in SHARED.items():
        if sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError("shared lattice dependency changed")
    sys.dont_write_bytecode = True
    sys.meta_path.insert(0, ImportGuard())
    sys.path[:0] = [str(engine_root), str(ROOT)]
    from s90_integrated import decode_dialogue

    report = measure(decode_dialogue)
    for name, mod in list(sys.modules.items()):
        if name.split(".")[0] in ("s90_integrated", "s90_lanes"):
            if not Path(mod.__file__).resolve().is_relative_to(engine_root):
                raise RuntimeError("mixed engine roots")
    report["revision"] = BASE if engine_root != ROOT else "worktree"
    return report


def compare(report, reference):
    for field in ("route", "suite_sha256", "script_sha256"):
        if report[field] != reference[field]:
            raise ValueError("incompatible freeze")
    if reference["revision"] != BASE:
        raise ValueError("unexpected reference")
    if report["groups"].keys() != reference["groups"].keys():
        raise ValueError("incompatible groups")
    delta = {}
    for group, before in {"total": reference["total"], **reference["groups"]}.items():
        after = report["total"] if group == "total" else report["groups"][group]
        for field in ("dialogues", "turns", "old", "new", "negative", "protected"):
            if after.get(field, 0) != before.get(field, 0):
                raise ValueError("incompatible denominators")
        delta[group] = {k: after.get(k, 0) - before.get(k, 0)
                        for k in set(before) | set(after) if after.get(k, 0) != before.get(k, 0)}
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--baseline", action="store_true", help="export only the pinned engine")
    mode.add_argument("--compare", action="store_true", help="include signed count changes vs 395c4d3")
    args = parser.parse_args()
    if args.baseline:
        with TemporaryDirectory(prefix="probe40-") as tmp:
            export_base(Path(tmp))
            report = run(Path(tmp))
    else:
        report = run(ROOT)
    if args.compare:
        report["delta"] = compare(report, json.loads(REFERENCE.read_text(encoding="utf-8")))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
