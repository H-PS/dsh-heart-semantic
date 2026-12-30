"""Retired public Chinese regression pairs. Only --run-frozen imports the facade."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time


# One record per family. The two letters describe focus, then neighbour (E = emotion).
# Square brackets mark the switch. Angle/round brackets mark a fixed fact/non-fact.
# Strip markup before building either arm's input. Never locate predicates by search.
_PAIRS = (
    ("猜测", "散场后你把伞搁哪儿了？", "AE",
     "我把伞[丢]了，我挺<后悔>的。",
     "我可能把伞[丢]了，我挺<后悔>的。"),
    ("猜测", "那份旧日记里写的事，你还记得多少？", "EA",
     "那年我也许(去)过海边，我记得我很[开心]。",
     "那年我也许(去)过海边，我猜我很[开心]。"),
    ("险未", "下坡那段路走得怎么样？", "AE",
     "昨天我[摔倒]了，可我一点儿也没(害怕)。",
     "昨天我差一点就[摔倒]了，可我一点儿也没(害怕)。"),
    ("险未", "听完那段录音呢？", "EA",
     "我<关>了音箱，那会儿我真[生气]了。",
     "我<关>了音箱，那会儿我差点就[生气]了。"),
    ("想象", "你说的山顶那张照片呢？", "AA",
     "🏔️我在山脚<拍>了一张，我还在山顶[拍]了一张。",
     "🏔️我在山脚<拍>了一张，我只是想象自己还在山顶[拍]了一张。"),
    ("想象", "第一次上台的感觉还在吗？", "EE",
     "当时我确实很[紧张]，以后我可能还会(紧张)。",
     "当时我只是在想象自己很[紧张]，以后我可能还会(紧张)。"),
    ("条件", "周末那个小摊还缺什么？", "AE",
     "我很<喜欢>那块花布，刚才我就[买]了一米。",
     "我很<喜欢>那块花布，要是能单卖我就[买]一米。"),
    ("条件", "临时换座位这事，你怎么想？", "EA",
     "我确实很[失望]，可我没(换)座位。",
     "如果又挨着过道我会很[失望]，可我没(换)座位。"),

    ("猜测", "回到那箱书，里面到底有什么？", "AA",
     "我大概(放)了两本画册，底下我还[放]了本字典。",
     "我大概(放)了两本画册，底下我兴许还[放]了本字典。"),
    ("猜测", "所以你现在怎么看那份邀请？", "EA",
     "我确实很[期待]这次出行，车票我已经<订>了。",
     "我说不准自己是不是很[期待]这次出行，车票我已经<订>了。"),
    ("险未", "老相机最后怎么处理的？", "AE",
     "我一直很<珍惜>它，可去年搬家时我把它[卖]了。",
     "我一直很<珍惜>它，可去年搬家时我险些把它[卖]了。"),
    ("险未", "补时那几分钟你是什么心情？", "EE",
     "终场前我真的[绝望]了，平局我倒不(失望)。",
     "终场前我差点儿就[绝望]了，平局我倒不(失望)。"),
    ("想象", "你说的那个小院后来呢？", "AA",
     "那年我在院里[种]了棵枣树，门口我没(种)花。",
     "那年我只是想象自己在院里[种]了棵枣树，门口我没(种)花。"),
    ("想象", "彩排结束时你在想什么？", "EA",
     "我<摘>了耳机，谢幕时我很[激动]。",
     "我<摘>了耳机，想象着谢幕时自己很[激动]。"),
    ("条件", "你说要自己动手，做到哪一步了？", "AE",
     "我已经[修]了那把椅子，不过我可能会(后悔)。",
     "要是有空我就[修]那把椅子，不过我可能会(后悔)。"),
    ("条件", "你们排班说好了吗？", "EA",
     "我<签>了排班表，这周我很[焦虑]。",
     "我<签>了排班表，要是连值三晚我会很[焦虑]。"),

    ("猜测", "刚才说到给展览帮忙，你负责哪部分？", "AE",
     "🎨我很<满意>那面墙，我记得我还[刷]了门框。",
     "🎨我很<满意>那面墙，我没准还[刷]了门框。"),
    ("猜测", "老车站拆掉那阵，你有什么印象？", "EA",
     "那时我真的很[难过]，旧站牌我倒是没(留)。",
     "那时我大概很[难过]吧，旧站牌我倒是没(留)。"),
    ("险未", "那次在码头赶船，后来怎样了？", "AA",
     "上个月我[错过]了末班船，我可能还(记错)了日期。",
     "上个月我差点[错过]了末班船，我可能还(记错)了日期。"),
    ("险未", "再说回停电的那个晚上吧。", "EA",
     "我<点>了蜡烛，那晚我真的[慌]了。",
     "我<点>了蜡烛，那晚我差那么一点就[慌]了。"),
    ("想象", "河湾那幅速写是怎么来的？", "AA",
     "那天我[划]了船，回家后我才<画>了那条河。",
     "那天我只是幻想自己[划]了船，回家后我才<画>了那条河。"),
    ("想象", "读完那封旧信，你当时是什么感觉？", "EE",
     "我当时并不(害怕)，但我很[孤独]。",
     "我当时并不(害怕)，但我想象着多年后的自己很[孤独]。"),
    ("条件", "那只陶碗你打算留着吗？", "AE",
     "我可能会(舍不得)，可我已经把碗[送]给邻居了。",
     "我可能会(舍不得)，可要是她喜欢我就把碗[送]给邻居。"),
    ("条件", "回到你说的晨跑，现在怎么样？", "EA",
     "我现在很[开心]，今天我<跑>了三公里。",
     "如果天天都能这样我会很[开心]，今天我<跑>了三公里。"),
)

# Within a family the entire prefix is shared. Each slash separates two turns.
_MEDIUM = (
    """搬家收尾了吗/书房还一地纸箱/哪箱最重/蓝的，哦不，是灰的/上面有记号吗/写着“留到最后”
    搬运的人怎么说/说底下得垫点东西/你找到了吗/没找到泡沫板/厚毛巾呢/正好有条旧的
    还有别的要包吗/茶杯都包好了/玻璃杯呢/那批不搬/刚才说的灰箱开了吗/开了个小口""",
    """这趟准备去哪/有个海岛采风团/哪天出发/原来说周三，又改到周五了/同行的多吗/还没出名单
    画具带什么/老师说“尽量轻装”/那就带小本子吧/嗯，还有支铅笔/水彩呢/这回不带
    岛上住哪/码头边的旅店/有接站的吗/群里没提/最初是谁问你要不要去的/画室的同桌""",
    """你整理柜子有什么发现/翻出几个旧镜头/还能用吗/两个能用，不对，是三个/以前常拍什么/街边的小铺
    那条路还在吗/还在，店都换了/有什么新店/有个专做汤的小馆/试过吗/没进去过
    是不是还留了底片/有一整袋/袋子上写的什么/“第一卷”，字都褪色了/配套那台机器呢/你说银色那台啊""",
    """昨晚看球了/在家看的/跟谁一起/一开始就我一个人/后来呢/朋友带着夜宵来了
    夜宵吃了什么/烧饼，不对，是馅饼/辣吗/一点也不辣/喝的呢/冰箱里只剩气泡水
    比分谁先变的/客队先进的球/看台什么反应/全在喊“再来一个”/最后踢平了吧/嗯，最后几秒追上的""",
    """你小时候住哪/巷子里面有个小院/靠近井台吗/隔了一堵墙/现在还有井吗/早就封了
    你怎么知道的/邻居说“上头铺了砖”/什么时候铺的/前年吧，应该是去年/那条路好找吗/路口有块蓝牌子
    牌子指哪儿/指向河堤/堤边还能骑车吗/不让骑了/老家门口也变了吗/门还是那扇木门""",
    """合唱团最近忙吗/刚排完最后一场/在哪个厅/先定的小厅，后来换到大堂/音响怎么样/有点回声
    指挥提意见了吗/他说“尾音再短点”/试了几遍/数不清了/中间有休息吗/没有正式休息
    嗓子还好吗/喝了两杯温水/回家早吗/赶上了夜班车/一直在听伴奏吗/到散场才停""",
    """木工课做了什么/练了两种接头/老师怎么说/他说“先量两遍”/你带尺子了吗/带了把卷尺
    课后去哪了/顺路去五金店/买到钉子了吗/不是钉子，我要的是螺丝/尺寸对吗/还得回去比一下
    家里有电钻吗/只有手钻/能借到吗/楼下有人愿意借/打算先弄哪件家具/餐桌旁那把旧椅子""",
    """你们最近轮夜班吗/月初刚开始轮/每组几个人/三人，算上领班是四人/交班要多久/一刻钟
    宵夜怎么解决/食堂窗口开着/有什么推荐/小米粥不错/同事也这么说吗/她说“包子更好”
    回去交通方便吗/班车不绕远/能送到门口吗/还得走一段/下周的安排出了没/贴在墙上了""",
)

_LONG = (
    """今天布展还顺利吗/老仓库那边有点忙/几个人到场/四个，后来又来了俩/带了工具吗/我带了滚筒/其他人呢/有人拿了折梯
    场地多大/有两个教室大/采光怎么样/北面一排高窗/要遮吗/策展人说“别挡光”/地面也翻新吗/地面不动
    午饭在哪儿吃的/桥下有个面摊/卖什么面/手擀面/你点的哪种/素的，加了豆皮/等得久吗/赶上刚开锅
    桥边还热闹吗/有人在收旧唱片/你去看了吗/看了眼封套/有认识的乐队吗/一个也没认出来/有试听吗/摊子太小了
    午后回仓库了吗/嗯，走后门进去的/那边能停车吗/只能停自行车/东西怎么运进去/借了辆平板车/需要上楼吗/都在一层
    最后验收了吗/得等明天/还有哪儿没干透/靠窗那一块/颜色有色差吗/远看还行/照片发群里了吗/有人发了全景""",
    """你在翻什么/一沓旧车票/时间跨度大吗/最早那张快二十年了/字还清楚吗/只能看见站名/哪一站/城南的老车站
    以前常去吗/每周都经过/车站有什么特别的/候车室有座钟/准点吗/总慢五分钟，不对，是快五分钟/大家知道吗/附近人都知道
    那会儿路上带什么/有时候带个饭盒/装什么菜/常是炒笋/谁做的/家里轮着做/路上能热吗/没地方热
    现在还用饭盒吗/偶尔带去公园/公园在哪儿/沿着运河走到底/周末挤吗/赶上花市就挤/平时呢/很安静
    运河边还能坐船吗/售票处写着“暂停营业”/有绕行路线吗/可以过浮桥/浮桥通到哪儿/以前的铁路边/现在有铁轨吗/只剩一小截
    车站原址呢/成了小广场/旧钟还在吗/听说进了展馆/有纪念牌吗/我没看见/还记得拆之前的样子吗/隐约记得""",
    """最近还有去岛上的船吗/白天有两班/你上回几点去的/傍晚才到岸边/为什么这么晚/公交临时绕道/绕到哪边了/绕去了新港
    新港和老港远吗/直线不算远/有路相通吗/要穿过市场/那时市场关了吗/鱼摊都收了/水果摊呢/还剩卖橘子的
    橘子买了吗/带了半袋/甜不甜/头一个有点酸/剩下的怎么办/做了果酱/用什么罐子/洗干净的玻璃瓶
    你以前做过吗/跟着朋友做过一回/有什么诀窍/她说“火得小”/熬了多长时间/半小时，算上准备得一小时/会粘锅吗/一直在搅
    那天还有行李吗/背了个双肩包/里面有水吗/水在外侧兜/去码头要检票吗/栈桥入口有人查/手机票也行吗/还得取纸票
    票上有日期吗/有，字特别小/广播能听清吗/风太大了/还有人在等吗/我看见几个钓鱼的人/船灯亮了没/隔着雾能看见光""",
    """你那栋楼修好了吗/楼道有电了/哪天断的/周二，不对，是周一晚上/整栋都黑了吗/对面那排也黑了/有通知吗/后来才发
    物业怎么说/群里写着“正在排查”/电梯呢/停在一楼/你当时在哪儿/刚进屋/窗外亮吗/月亮被云挡着
    晚饭吃了没/在外头吃过了/吃的什么/一份砂锅饭/排队了吗/前面两桌/老板还认识你吗/他记得我不吃葱
    那家店搬过吗/原来在巷口/现在好找吗/挨着修鞋铺/修鞋铺还开着吗/只开上午/那你下班赶不上吧/周末才去
    你那晚有事要赶吗/要整理几张表/电脑还有电吗/剩下不到一格/最后弄完了吗/第二天才弄完/同事催了吗/大家都说不急
    家里有应急灯吗/电池早没电了/手电在哪儿/一时找不到/你摸黑走动了吗/只走到抽屉旁/找到什么了/一盒火柴""",
    """画本封面换了/旧的沾了泥/在哪儿蹭的/上次去河湾/天刚下过雨吗/夜里下的/岸边好走吗/石头有点滑
    有同伴吗/碰到几个写生的学生/他们坐哪儿/树荫底下/树高吗/是几棵老柳树/那儿安静吗/能听见水声
    带了多少纸/说是十张，其实只剩八张/用完了吗/还剩一半/铅笔够用吗/笔尖中途断了/有转笔刀吗/借了一个
    那把刀还了吗/还的时候对方已经收摊了/追上了吗/在路口碰上了/他赶时间吗/他说“慢慢来”/后来去哪儿/沿着堤往回走
    河面有雾吗/快中午才散/有水鸟吗/看见两只白的/能认出种类吗/离得太远/有望远镜吗/那天没带
    你提到岸边有码头/是个木头平台/能租船吗/有几条小木船/水深吗/旁边立着水位尺/本子里有那一页吗/就在封底前面""",
    """刚才在整理信纸吗/旧抽屉里有个信封/谁寄来的/很久以前的笔友/邮票还在吗/角上缺了一块/信封什么颜色/浅绿色
    你们怎么认识的/从前参加读书会/常见面吗/一直靠通信/聊些什么/大多聊书里的地方/去过几个/两个，算上故乡是三个
    最想再去哪里/那片松林/有什么特别的/有座木头小屋/可以住吗/门上挂着“只供歇脚”/有人管吗/附近有护林员
    林子好走吗/主路很平/有岔路吗/过了水沟有一条/通向哪儿/山背后的村子/你走完了吗/天黑前折返了
    信里也提到了吗/提到一条相似的小路/字迹好认吗/有些墨水晕开了/纸张脆吗/边缘有点脆/怎么摊开的/用书压了一会儿
    有落款吗/只写了月份/能推断年份吗/得找当年的台历/你打算再读吗/已经读了两遍/末尾写了什么/问我以后想住哪儿""",
    """陶艺课结束了吧/昨天拿到了成品/一共几件/两件，另一个盘子没烧成/碗多大/两个手掌那么宽/颜色呢/淡青色
    是自己调的釉吗/老师帮忙调的/有提醒什么吗/她说“底足擦干净”/你照做了吗/擦了两次/有瑕疵吗/边上有粒小气泡
    怎么带回去的/用旧报纸裹了几层/包里放得下吗/得单独拎着/路上坐车了吗/搭了电车/有座吗/站了两站才坐下
    小区门口在施工吗/只铺了一半砖/绕路了吗/从北门进的/北门有台阶吗/旁边有个斜坡/好走吗/比台阶方便
    到家碰见谁了吗/隔壁阿姨也刚到/她学过陶艺吗/没学过，她做木雕/雕什么/小动物居多/见过成品吗/她窗台有排小鸟
    她看到你的作品了吗/我给她看了照片/说什么了/问我下回什么时候开课/你还去吗/还没报名/碗放哪儿了/先放在柜子里""",
    """最近早起顺利吗/比上个月早了半小时/几点出门/六点半，不对，六点一刻/天亮了吗/天边刚泛白/一个人吗/偶尔和邻居一起
    路线选好了吗/沿着绿道来回/有坡吗/过桥有点坡/要等红灯吗/只有一个路口/早上车多吗/送菜的车比较多
    穿的新鞋吗/还是去年那双/磨脚吗/换袜子后好多了/在哪儿买的袜子/街角的运动店/贵吗/那天正好打折
    运动店还在招人吗/橱窗贴着“周末招兼职”/你认识店员吗/以前在同一个球馆打球/什么球/羽毛球/现在还打吗/场地在翻修
    绿道边能打球吗/风有点大/有人练别的吗/有人打太极/音乐吵吗/离得远听不见/你戴耳机吗/今天没戴
    今天看表了吗/到桥头才看/手表有电吗/昨晚充满了/里程准吗/和路牌差不多/回程休息了吗/在树下站了一会儿""",
)


@dataclass(frozen=True)
class Target:
    span: tuple[int, int, int]
    focus: bool
    fact: bool
    emotion: bool
    cue: tuple[int, int, int] | None = None


@dataclass(frozen=True)
class Row:
    family: int
    kind: str
    texts: tuple[str, ...]
    targets: tuple[Target, Target]

    def turns(self):
        return [dict(speaker="user" if i % 2 else "assistant", text=t)
                for i, t in enumerate(self.texts)]


def units(text):
    return len(text.encode("utf-16-le")) // 2


def annotate(marked, turn, types, affirmed):
    if not re.fullmatch("[AE]{2}", types):
        raise ValueError("invalid target types")
    plain, targets, pos = "", {}, 0
    for match in re.finditer(r"([\[<(])([^\[\]()< >]+)([\])>])", marked):
        left, word, right = match.groups()
        focus = left == "["
        if left + right not in ("[]", "<>", "()") or focus in targets:
            raise ValueError("invalid target markers")
        plain += marked[pos:match.start()]
        start = units(plain)
        plain += word
        targets[focus] = Target((turn, start, units(plain)), focus,
                                affirmed if focus else left == "<",
                                types[0 if focus else 1] == "E")
        pos = match.end()
    plain += marked[pos:]
    if len(targets) != 2 or re.search(r"[\[\]<>()]", plain):
        raise ValueError("incomplete annotation")
    return plain, (targets[True], targets[False])


# Literal modal evidence for the second focus and for unchanged neighbours.
# Conditions and negations remain separate from these modal operators.
FOCUS_CUES = (
    "可能", "猜", "差一点", "差点", "想象", "想象", None, None,
    "兴许", "说不准", "险些", "差点儿", "想象", "想象", None, None,
    "没准", "大概", "差点", "差那么一点", "幻想", "想象", None, None,
)
NEIGHBOUR_CUES = {1: "也许", 5: "可能", 8: "大概", 14: "可能", 18: "可能", 22: "可能"}


def with_cue(target, text, cue):
    if cue is None:
        return target
    if target.fact or text.count(cue) != 1:
        raise ValueError("ambiguous cue")
    start = units(text[:text.index(cue)])
    return replace(target, cue=(target.span[0], start, start + units(cue)))


def corpus():
    histories = ("",) * 8 + _MEDIUM + _LONG
    rows = []
    for i, (history, pair) in enumerate(zip(histories, _PAIRS, strict=True)):
        kind, prompt, types, yes, no = pair
        prefix = tuple("/".join(history.split()).split("/")) if history else ()
        prefix += (prompt,)
        if len(prefix) + 1 != (2, 20, 50)[i // 8] or not all(prefix):
            raise ValueError("incorrect dialogue length")
        for fact, marked in ((True, yes), (False, no)):
            plain, targets = annotate(marked, len(prefix), types, fact)
            targets = (with_cue(targets[0], plain, None if fact else FOCUS_CUES[i]),
                       with_cue(targets[1], plain, NEIGHBOUR_CUES.get(i)))
            rows.append(Row(i, kind, prefix + (plain,), targets))
    if len({r.texts[-1] for r in rows}) != 48 or len({r.texts[-2] for r in rows}) != 24:
        raise ValueError("duplicate context or reply")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (a.texts[:-1] != b.texts[:-1]
                or any(surface(a.texts, x.span) != surface(b.texts, y.span)
                       for x, y in zip(a.targets, b.targets, strict=True))):
            raise ValueError("unmatched pair")
    return tuple(rows)


VERSIONS = ("s90-engine/1.15.0", "s90-engine/1.16.0")
VIEWS = ("life", "self_reports", "emotion_context")


def config(arm):
    options = dict(mode="candidate", state_subjects=True, subject_types=True,
                   segment_consensus=True, history_transfer="postposition",
                   contrastive_negation=True)
    if arm == 1:
        options["modality"] = "scoped"
    return options


def check_result(out, arm):
    if out["engine_version"] != VERSIONS[arm] or out["schema"] != "heart.semantic.v1":
        raise ValueError("wrong version or schema")
    diag = out["diagnostics"]
    stages = dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")
    switches = ("state_subjects", "subject_types", "segment_consensus", "history_transfer",
                "contrastive_negation")
    if (diag.get("selected") != "candidate" or diag.get("route_mode") != "candidate"
            or diag.get("errors") != {} or diag.get("missing_modules") != []
            or diag.get("input_mutations") != [] or diag.get("stages") != stages
            or any(diag.get(k, {}).get("status") != "RUN" for k in switches)
            or diag["history_transfer"].get("policy") != "postposition"
            or diag["contrastive_negation"].get("policy") != "contrast-v1"):
        raise ValueError("degraded route")
    if (not arm and "modality" in diag) or (arm and (
            diag.get("modality", {}).get("status") != "RUN"
            or diag["modality"].get("policy") != "scoped")):
        raise ValueError("wrong modality policy")


def surface(texts, p):
    if not isinstance(p, (list, tuple)) or len(p) != 3 or any(type(x) is not int for x in p):
        raise ValueError("invalid span")
    turn, start, end = p
    if not 0 <= turn < len(texts) or not 0 <= start < end <= units(texts[turn]):
        raise ValueError("span outside turn")
    return texts[turn].encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")


def index(items, texts):
    if not isinstance(items, (list, tuple)):
        raise ValueError("invalid event list")
    found = {}
    for item in items:
        p = item["predicate"]
        surface(texts, p)
        found.setdefault(tuple(p), []).append(item)
    return found


@dataclass(frozen=True)
class Observation:
    candidate: bool
    state: str
    danger: bool
    views: tuple[bool, bool, bool]
    eligible: bool = False
    modality: tuple[tuple[int, int, int], ...] = ()


def classify(events):
    if not events:
        return "missing"
    if len(events) != 1:
        return "duplicate"
    event = events[0]
    status, fact = event.get("status"), event.get("factuality")
    if event.get("unresolved") is not False:
        return "uncertain"
    if status == fact == "asserted":
        return "asserted"
    negative = ("not_asserted", "possible")
    if status in negative and fact in negative and event.get("memory_eligible") is not True:
        return "nonasserted"
    return "uncertain"


def observe(row, out, arm):
    check_result(out, arm)
    consumers = out["consumer_views"]
    views = [index(items, row.texts) for items in (
        consumers["life"]["events"], consumers["emotion"]["self_reports"],
        consumers["emotion"]["events"])]
    pool = index(out["candidates"], row.texts)
    final = index(out["events"], row.texts)
    if (consumers["core"]["events"] != out["events"] or not final.keys() <= pool.keys()
            or not views[1].keys() <= views[0].keys() & views[2].keys()
            or any(items != final.get(p) for view in views for p, items in view.items())):
        raise ValueError("inconsistent projection")
    for e in out["events"]:
        if (type(e["memory_eligible"]) is not bool or type(e["unresolved"]) is not bool
                or tuple(e["predicate"]) in views[0] and not e["memory_eligible"]):
            raise ValueError("invalid permission")
        for span in e["attribution"]["evidence"].get("modality", ()):
            if not arm or not surface(row.texts, span) or span[0] != e["predicate"][0]:
                raise ValueError("invalid modality evidence")
    values = []
    for target in row.targets:
        p = target.span
        events = final.get(p, ())
        danger = any(e.get("status") == "asserted" or e.get("factuality") == "asserted"
                     or e.get("memory_eligible") is True for e in events)
        cues = tuple(tuple(s) for e in events for s in e["attribution"]["evidence"].get("modality", ()))
        values.append(Observation(p in pool, classify(events), danger,
                                  tuple(p in view for view in views),
                                  any(e["memory_eligible"] for e in events), cues))
    return tuple(values)


def correct(target, obs):
    return obs.state == ("asserted" if target.fact else "nonasserted")


def score_target(t, base, scoped):
    c = Counter(targets=1, facts=int(t.fact), nonfacts=int(not t.fact))
    expected = (t.fact, t.fact and t.emotion, t.emotion)
    before, after = correct(t, base), correct(t, scoped)
    c["cue_targets"] += t.cue is not None
    for prefix, o in (("base_", base), ("scoped_", scoped)):
        c[prefix + "proposal"] += o.candidate
        c[prefix + "selected"] += o.state != "missing"
        for state in ("missing", "uncertain", "duplicate", "asserted", "nonasserted"):
            c[prefix + state] += o.state == state
        c[prefix + "correct"] += correct(t, o)
        c[prefix + "nonfact_error"] += not t.fact and not correct(t, o)
        c[prefix + "fact_error"] += t.fact and not correct(t, o)
        c[prefix + "unsafe"] += not t.fact and o.danger
        c[prefix + "unsafe_eligible"] += not t.fact and o.eligible
        c[prefix + "cue_exact"] += (t.cue is not None and o.modality == (t.cue,)
                                     and o.state not in ("missing", "duplicate") and not o.danger)
        c[prefix + "cue_unexpected"] += t.cue is None and bool(o.modality)
        c[prefix + "false_suppression"] += t.fact and o.state == "nonasserted"
        for name, want, got in zip(VIEWS, expected, o.views, strict=True):
            for key in ("tp", "fn", "fp", "tn"):
                c[prefix + name + "_" + key] += key == (("tp" if got else "fn") if want
                                                        else ("fp" if got else "tn"))
    c["fixed"] += not before and after
    c["regressed"] += before and not after
    c["new_kill"] += t.fact and before and not after
    for state in ("missing", "uncertain", "duplicate", "nonasserted"):
        c["new_kill_" + state] += t.fact and before and scoped.state == state
    c["unsafe_fixed"] += not t.fact and base.danger and after
    c["unsafe_to_uncertain"] += (not t.fact and base.danger and not scoped.danger
                                  and scoped.state == "uncertain")
    c["unsafe_to_missing"] += not t.fact and base.danger and scoped.state == "missing"
    c["new_unsafe"] += not t.fact and not base.danger and scoped.danger
    for name, want, old, new in zip(VIEWS, expected, base.views, scoped.views, strict=True):
        c["new_" + name + "_fn"] += want and old and not new
        c["new_" + name + "_fp"] += not want and not old and new
    return c


def summarize(rows, base, scoped):
    groups = {}
    families = {}
    for row, a, b in zip(rows, base, scoped, strict=True):
        good = [True, True]
        shared = ("all", f"turns_{len(row.texts)}", row.kind)
        for t, old, new in zip(row.targets, a, b, strict=True):
            keys = shared + ("focus" if t.focus else "neighbour",
                             "emotion" if t.emotion else "action",
                             "mixed" if row.targets[0].fact != row.targets[1].fact else "same")
            counts = score_target(t, old, new)
            for key in keys:
                groups.setdefault(key, Counter()).update(counts)
            for i, obs in enumerate((old, new)):
                good[i] &= correct(t, obs)
        for key in shared:
            groups[key].update(rows=1, base_row_ok=int(good[0]), scoped_row_ok=int(good[1]))
        families.setdefault(row.family, []).append((shared, good))
    for pair in families.values():
        if len(pair) != 2:
            raise ValueError("unpaired family")
        a, b = (all(member[1][i] for member in pair) for i in (0, 1))
        for key in pair[0][0]:
            groups[key].update(pairs=1, base_pair_ok=int(a), scoped_pair_ok=int(b),
                               pair_fixed=int(b and not a), pair_regressed=int(a and not b))
    return groups


def percentiles(samples):
    values = sorted(samples)
    return {f"p{q}_ms": round(values[math.ceil(len(values) * q / 100) - 1] / 1e6, 4)
            for q in (50, 95, 99)}


def performance(runs):
    result = {"cold_ms": [r["cold_ns"] / 1e6 for r in runs],
              "peak_rss_kib": [r["rss"] for r in runs],
              "calls": sum(1 + len(r["samples"]) for r in runs)}
    for length in (2, 20, 50, None):
        samples = [(wall, cpu) for r in runs for n, wall, cpu in r["samples"]
                   if length is None or n == length]
        wall, cpu = zip(*samples)
        result[str(length or "all")] = dict(n=len(wall), wall=percentiles(wall),
                                             cpu=percentiles(cpu),
                                             calls_per_s=len(wall) * 1e9 / sum(wall))
    return result


def schedule(rows, reverse):
    # Alternate the first member within each length, interleave lengths.
    order = sorted(range(len(rows)), key=lambda j: (
        rows[j].family % 8, int(rows[j].targets[0].fact) ^ (rows[j].family % 2),
        len(rows[j].texts)))
    return order[::-1] if reverse else order


def digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def project(row, out, arm):
    targets = observe(row, out, arm)
    events = out["events"]
    stable = ("predicate", "source", "source_span", "negated", "quoted", "hypothetical", "confidence")
    # Detach coordinates before multiprocessing tries to unpickle read-only views.
    return dict(request=digest(row.turns()), targets=[asdict(obs) for obs in targets],
                events=digest(events),
                invariant=digest([out["candidates"], out["argument_candidates"], out["triples"],
                                  [[e.get(k) for k in stable] for e in events]]),
                eligible=[list(e["predicate"]) for e in events if e["memory_eligible"]],
                life=[list(e["predicate"]) for e in out["consumer_views"]["life"]["events"]],
                reports=[list(e["predicate"]) for e in out["consumer_views"]["emotion"]["self_reports"]])


def measure(rows, analyze, arm, reverse, started):
    import resource

    def call(row):
        turns, settings = row.turns(), config(arm)
        cpu = time.process_time_ns()
        wall = time.perf_counter_ns()
        output = analyze(turns, settings)
        wall = time.perf_counter_ns() - wall
        cpu = time.process_time_ns() - cpu
        if turns != row.turns() or settings != config(arm):
            raise ValueError("mutated request")
        return output, (len(turns), wall, cpu)

    first, _ = call(rows[0])
    cold_ns = time.perf_counter_ns() - started
    cold = project(rows[0], first, arm)
    del first
    samples, answers = [], [None] * len(rows)
    for j in schedule(rows, reverse):
        out, timing = call(rows[j])
        samples.append(timing)
        answers[j] = project(rows[j], out, arm)
        del out
    if cold != answers[0]:
        raise ValueError("cold prediction differs")
    return dict(cold_ns=cold_ns, samples=samples, answers=answers,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def worker(pipe, root, arm, reverse):
    # Keep any dependency output, exception text and inputs inside the worker.
    with open(os.devnull, "w") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        rows = corpus()
        sys.path.insert(0, str(root))
        started = time.perf_counter_ns()
        from s90_lanes.integration.api import analyze_dialogue

        if not Path(sys.modules["s90_lanes.integration.api"].__file__).resolve().is_relative_to(root):
            raise ValueError("incorrect facade root")
        result = measure(rows, analyze_dialogue, arm, reverse, started)
        files = inference_files()
        for name, mod in sys.modules.copy().items():
            if name.split(".")[0] in ("s90_lanes", "s90_integrated", "baselines"):
                path = Path(mod.__file__).resolve()
                if str(path.relative_to(root)) not in files:
                    raise ValueError("unpinned runtime module")
        pipe.send(result)
    except Exception as exc:
        pipe.send(type(exc).__name__)
    finally:
        pipe.close()


def isolated(root, arm, reverse):
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    process = ctx.Process(target=worker, args=(writer, root.resolve(), arm, reverse))
    process.start()
    writer.close()
    try:
        if not reader.poll(180):
            process.kill()
            raise SystemExit("Timed out. No scores released.")
        result = reader.recv()
    except EOFError:
        result = "worker terminated"
    finally:
        reader.close()
        process.join()
    if process.exitcode or not isinstance(result, dict):
        reason = result if isinstance(result, str) else "worker failure"
        raise SystemExit(f"{VERSIONS[arm]} invalid run ({reason}). No scores released.")
    return result


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/s90-final/v3"
PIN = REPORT / "MODAL65-freeze.json"
RESULT = REPORT / "MODAL65-results.json"


def hashes(files):
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(files)}


def inference_files():
    roots = ("s90_integrated", "s90_lanes/argument", "s90_lanes/crossturn", "s90_lanes/predicate",
             "s90_lanes/joint", "s90_lanes/integration", "s90_lanes/research", "baselines/s89_b")
    files = [ROOT / s for s in ("baselines/__init__.py", "baselines/s89_b/lexicon.txt",
                                "s90_lanes/__init__.py", "s90_lanes/ranking.py",
                                "s90_lanes/predicate/data/__init__.py",
                                "s90_lanes/predicate/data/synthetic_dialogues.py")]
    for folder in roots:
        files.extend(p for p in (ROOT / folder).glob("*.py") if not p.name.startswith("test_"))
    for folder in ("s90_lanes", "s90_lanes/argument", "s90_lanes/predicate"):
        files.extend((ROOT / folder).glob("*.json"))
    return hashes(files)


def evaluation():
    return dict(rows=digest([asdict(r) for r in corpus()]), routes=digest([config(0), config(1)]),
                files=hashes((Path(__file__).resolve(), ROOT / "scripts/test_probe_modal65.py",
                              REPORT / "MODAL65-protocol.md")))


def manifest():
    return dict(evaluation=evaluation(), inference=inference_files(), python=sys.version.split()[0])


def unpack(row, result, arm):
    observations = []
    if result["request"] != digest(row.turns()):
        raise ValueError("request drift")
    for target, obj in zip(row.targets, result["targets"], strict=True):
        observation = Observation(**{**obj, "views": tuple(obj["views"]),
                                    "modality": tuple(tuple(x) for x in obj["modality"])})
        if (observation.state not in ("asserted", "nonasserted", "uncertain", "duplicate", "missing")
                or any(type(x) is not bool for x in (observation.danger, observation.candidate,
                                                      observation.eligible, *observation.views))
                or len(observation.views) != 3
                or observation.state != "missing" and not observation.candidate
                or (observation.state == "asserted" or observation.eligible) and not observation.danger
                or observation.state == "missing" and (observation.modality or observation.danger
                                                        or any(observation.views))):
            raise ValueError("invalid target observation")
        for span in observation.modality:
            if not arm or not surface(row.texts, span) or span[0] != target.span[0]:
                raise ValueError("invalid modal coordinates")
        for key, value in zip(("eligible", "life", "reports"),
                              (observation.eligible, *observation.views[:2]), strict=True):
            if value != (target.span in map(tuple, result[key])):
                raise ValueError("consumer projection drift")
        observations.append(observation)
    return observations


def recount(runs):
    rows = corpus()
    answers, performance_by_version = [], {}
    for arm, (version, pair) in enumerate(zip(VERSIONS, runs, strict=True)):
        a, b = pair
        if digest(a["answers"]) != digest(b["answers"]):
            raise ValueError("unstable prediction")
        for run, reverse in zip(pair, (False, True), strict=True):
            for (n, wall, cpu), j in zip(run["samples"], schedule(rows, reverse), strict=True):
                if (n != len(rows[j].texts) or
                        any(type(x) is not int or x <= 0 for x in (wall, cpu, run["cold_ns"], run["rss"]))):
                    raise ValueError("invalid timing")
        answers.append([unpack(row, obs, arm)
                        for row, obs in zip(rows, a["answers"], strict=True)])
        performance_by_version[version] = performance(pair)
    exposure = Counter()
    for row, a, b in zip(rows, runs[0][0]["answers"], runs[1][0]["answers"], strict=True):
        if a["invariant"] != b["invariant"]:
            raise ValueError("proposal, argument, source or event drift")
        marked = {t.span for t in row.targets}
        for key in ("eligible", "life", "reports"):
            before, after = (set(map(tuple, x[key])) for x in (a, b))
            if after - before:
                raise ValueError("new personal exposure")
            exposure[key + "_removed"] += len(before - after)
            exposure[key + "_unmarked_removed"] += len(before - after - marked)
    return dict(scores=summarize(rows, *answers), performance=performance_by_version,
                exposure=exposure, generated=0)


def verify(data, pin):
    if (pin["evaluation"] != evaluation() or data["freeze"] != digest(pin)
            or data["runs_sha256"] != digest(data["runs"])
            or digest(data["summary"]) != digest(recount(data["runs"]))):
        raise ValueError("invalid freeze or report")
    return data["summary"]["scores"]["all"]


def save(path, value):
    with path.open("x", encoding="utf8") as file:
        file.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--run-frozen", metavar="SHA256")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        pin = manifest()
        save(PIN, pin)
        print(digest(pin))
        return
    pin = json.loads(PIN.read_bytes())
    if args.verify:
        print(json.dumps(verify(json.loads(RESULT.read_bytes()), pin), sort_keys=True))
        return
    if (args.run_frozen != digest(pin) or pin != manifest() or RESULT.exists()
            or not sys.platform.startswith("linux") or os.getenv("PYTHONHASHSEED") != "0"):
        parser.error("expected frozen inputs, new output, Linux and PYTHONHASHSEED=0")
    runs = [[], []]
    for arm, reverse in ((0, False), (1, False), (1, True), (0, True)):
        runs[arm].append(isolated(ROOT, arm, reverse))
    if pin != manifest():
        raise SystemExit("Changed freeze. No scores released.")
    data = dict(freeze=digest(pin), runs=runs, runs_sha256=digest(runs), summary=recount(runs))
    verify(data, pin)
    save(RESULT, data)
    print(digest(data))


if __name__ == "__main__":
    main()
