"""Bounded predicate lattice in code points; export UTF-16 only at the boundary."""

import re
from dataclasses import dataclass
from pathlib import Path


LEXICON = Path(__file__).with_name('lexicon.txt')
KINDS = {}
for line in LEXICON.read_text(encoding='utf-8').splitlines():
    kind, *words = line.split()
    for word in words:
        KINDS[word] = kind

TIME = re.compile(r'(?:上个|下个|这个|上|下|本)?(?:周|星期|礼拜)[一二三四五六日天末]|'
                  r'(?:前天|昨天|今天|明天|后天|那天|明日|昨日|[上本下]周|[上本下]个?月|去年|今年|明年)'
                  r'(?:早上|早晨|上午|中午|下午|傍晚|晚上)?|昨晚|今晚|明晚|今早|昨夜|今晨|'
                  r'早上|早晨|上午|中午|下午|傍晚|晚上|凌晨|[零一二三四五六七八九十两\d]+点半?')
BOUND = re.compile(r'[，。？！、；,.!?;：:\n“”「」"…]+')
ECHO = re.compile(r'也是|一样|也(?:要|会)?(?=[啊呀哦呢。！？!?]*$)')
NAME = re.compile(r'(?:我|你|他|她)?(?:爸爸|爸|妈妈|妈|爷爷|奶奶|外婆|外公|姐姐|妹妹|哥哥|弟弟|哥|姐|弟|妹|嫂子|儿子|女儿|孩子|媳妇|老婆|老公|丈夫|妻子|朋友|同事|室友|同学|老师|邻居|老板|表哥|表姐|表弟|表妹|堂哥|舅舅)|'
                  r'(?:小|阿|老)[\u4e00-\u9fff]|[\u4e00-\u9fff](?:老师|师傅|经理|医生|叔叔|阿姨)|[A-Z][a-zA-Z]+')
HUMAN = re.compile(r'(?:' + NAME.pattern + r')|我们|你们|他们|她们|我|你|您|他|她|谁|那个人')
ADVERB = re.compile(r'^(?:如果|要是|假如|万一|只要|假设|即使|倘若|听说|据说|据称|听闻|听人说|原来|后来|接着|然后|之后|结果|其实|不过|但是|可惜|所以|因为|终于|已经|刚刚|刚才|之前|以前|当时|现在|最近|一直|准备要|打算|计划|可能|大概|应该|似乎|好像|也许|真的|特别|有点儿?|一点也|根本|怎么|还是|正在|又要|一定|差点|赶紧|顺便|麻烦|请|帮我|并没有|没有|并没|从没|并不|没能|不是|不太|未曾|别再|不再|都|也|还|又|就|再|先|才|刚|正|已|没|不|未|别|在|想|会|能|要|很|太|更|挺|真|是|可|却|得|总|只|才|又|也|那|啊|唉|哎|嗯|哦|啦|呀|嘛|吧|呢|了|着|过|的|\s)+')
TAIL = re.compile(r'(?:现在|最近|一直|已经|正在|特别|有点|后来|然后|刚刚|还是|刚才|就|都|也|又|还|才|再|很|很是|先|刚|要|会|想|真|太|没|没有|不|挺|在|是|能|的|呀|啊|呢|吧|嘛|哦|啦|过|了|着|一下子?|一遍|\s)+$')
RESULT = re.compile(r'完(?:成)?|好|光|干净|干|清楚|明白|坏|碎|丢|错|到手|成功|失败')
ASPECT = '了过着'
STOP = set('我你他她它谁吗呢吧呀啊嘛哦也又还就的是很太都再刚先要会能好把被给请帮有没不未别在得过了着和与及可是从到让将也想来去这那个什么怎么才')
CONTROL = re.compile(r'没有|并没|不再|已经|只好|突然|后来|刚才|刚刚|又|就|没|不|再|也|很|特别|正在|先|才|刚|还|要|想|会|挺|真')
LEXICAL_MAX = max(map(len, KINDS))


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    word: str
    kind: str
    signals: tuple

    def span(self, turn, offsets):
        return (turn, offsets[self.start], offsets[self.end])


def propose(text, previous=None, explore=False):
    protected = set()
    for regex in (TIME, HUMAN, re.compile(r'听说|据说|听闻|说到|我说|开玩笑|要是|听到消息|换个话题|说起来|回头|过去的|原来|没关系|谢谢|麻烦|别提|(?:也|又|小名|外号)叫|计划|记错|说错')):
        for match in regex.finditer(text):
            protected.update(range(*match.span()))
    pool = {}

    def offer(start, end, reason):
        if not 0 <= start < end <= len(text) or any(pos in protected for pos in range(start, end)):
            return
        word = text[start:end]
        if reason not in ('lex', 'echo') and (set(word) & STOP or not word.isalpha() or word.isascii()):
            return
        pool.setdefault((start, end), set()).add(reason)

    for start in range(len(text)):
        for end in range(start + 1, min(len(text), start + LEXICAL_MAX) + 1):
            if text[start:end] in KINDS:
                offer(start, end, 'lex')
        if text[start] in ASPECT:
            for size in (1, 2, 3):
                offer(start - size, start, 'aspect')
    for boundary in (CONTROL, HUMAN, TIME):
        for match in boundary.finditer(text):
            for size in (1, 2, 3):
                offer(match.end(), match.end() + size, 'modifier' if boundary == CONTROL else 'argument')
    if previous:
        for match in ECHO.finditer(text):
            offer(*match.span(), 'echo')
    if explore:
        for match in re.finditer(r'[\u4e00-\u9fff]+', text):
            for size in (1, 2, 3):
                offer(match.start(), match.start() + size, 'head')
                offer(match.end() - size, match.end(), 'tail')
    proposals = []
    for (start, end), reasons in pool.items():
        word = text[start:end]
        kind = previous['kind'] if 'echo' in reasons else KINDS.get(word, 'open')
        proposals.append(Cue(start, end, word, kind, tuple(sorted(reasons))))
    proposals.sort(key=lambda cue: (cue.kind == 'open', -len(cue.signals), cue.start, -cue.end))
    return sorted(proposals[:40], key=lambda cue: (cue.end, cue.start))


def prior(text, cue):
    before, after = text[:cue.start], text[cue.end:]
    if cue.kind == 'open':
        return 1.0 if 'aspect' in cue.signals and len(cue.signals) > 1 else -2.0
    if 'echo' in cue.signals:
        return 2.0
    if cue.word == '还' and not after.startswith(('了', '给', '过', '回', '书', '钱', '车')):
        return -4.0
    if cue.word in ('帮', '给', '让', '准备', '叫', '来', '去', '要', '问', '听', '等', '到', '点'):
        if after and after[0] not in ASPECT and not BOUND.match(after) and any(
                after[pos:pos + size] in KINDS for pos in range(min(5, len(after))) for size in (1, 2)):
            return -3.0
    if cue.word in ('叫', '告诉', '问') and re.search('说|叫|问|告诉|：“', text[cue.start:]) and re.search('[：“]', after):
        return -3.0
    if len(cue.word) == 1 and (before.endswith(('那', '这', '个', '件', '张', '份', '把', '一', '本')) or
                              after.startswith(('子', '机', '箱', '片', '心', '头', '件', '费', '店', '房', '包', '场', '架', '板', '夹', '纸', '室')) or
                              before.endswith(('球', '门', '快', '邮', '出', '包', '老', '小', '阿'))):
        return -2.5
    return 2.0 * len(cue.word) + (0.5 if 'aspect' in cue.signals else 0.0) - 0.4


def paths(text, cues, ranker, width=4):
    chart = [[(0.0, ())]]
    endings = {}
    for cue in cues:
        endings.setdefault(cue.end, []).append(cue)
    for end in range(1, len(text) + 1):
        options = chart[-1].copy()
        for cue in endings.get(end, []):
            value = ranker.predicate(text, cue) if ranker else prior(text, cue)
            if value < -1:
                continue
            for score, path in chart[cue.start]:
                adjacent = path and path[-1].end == cue.start
                penalty = 2.2 if adjacent else 0
                options.append((score + value - penalty, path + (cue,)))
        chart.append(sorted(options, key=lambda pair: -pair[0])[:width])
    return chart[-1]
