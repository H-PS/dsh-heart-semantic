"""Original synthetic paired continuations. Never feed marks, types or labels to the model."""
from collections import Counter
from itertools import product
import re
from unicodedata import normalize

from scripts import audit_history53, audit_perspective41, blind43_data, blind55, study_origin56 as study
from scripts.blind55 import require
from s90_lanes.eval.dataset import fingerprints, surface

# @ ... @ brackets the head (without the localizer), % ... % the source object.
# Both continuations have a marked predicate. Only the first inherits this place.
# Each three consecutive families have short, 20 and 50 turns respectively.
PAIRS = (
    ('local', ('A@罐@里怎么还有%桂花%？',), 'B我*放*的呀。', 'B我*放*在瓷碟了。'),
    ('local', ('B@竹筐@里咋有%毛线%？',), 'A我*搁*的啊。', 'A我*搁*在衣柜。'),
    ('local', ('A@灯罩@上有%贴纸%！',), 'A想起来了，是我*贴*的。', 'A我*贴*在门板上了。'),
    ('origin', ('A@瓷盆@里怎么会有%贝壳%？',), 'B是我*放*进去的。', 'B是我*捡*回来的。'),
    ('origin', ('B@餐车@上怎么有%砚台%呀？',), 'A我*搁*的呀。', 'A我*买*的呀。'),
    ('origin', ('A@包@里怎么有%皮尺%啊？',), 'B我*放*的呢。', 'B我*借*的。'),
    ('denial', ('B@斗柜@里为啥有%松果%？',), 'A我没*放*啊。', 'A我没*捡*过。'),
    ('denial', ('A@架子@上怎么有%糖罐%？',), 'B不是我*搁*的。', 'B不是我*买*的。'),
    ('denial', ('B@篓子@里有%橙子%？',), 'A我没*放*呢。', 'A我没*买*呢。'),
    ('repair', ('A木箱里有银扣。', 'A不对，我把图看反了。', 'A@布兜@里才有%银扣%。'),
     'B我*放*的啦。', 'B我*放*在走廊。'),
    ('repair', ('B抽屉里有牙刷。', 'B我撤回上一句。', 'B@花瓶@里怎么会有%牙刷%？'),
     'A是我*搁*的。', 'A我*搁*在窗台。'),
    ('repair', ('A篮子里怎么有信封？', 'A更正一下，@托盘@上有%信封%。'),
     'B我刚*放*的。', 'B我刚*放*到书房。'),
    ('quote', ('A@柜@里怎么有%棋子%呀？',), 'B老陈说：“是我*放*的。”', 'B老陈说：“我*买*的。”'),
    ('quote', ('B@藤椅@上怎么有%毛毡%？',), 'A她说：“我*搁*的。”', 'A她说：“我*搁*在茶几上。”'),
    ('quote', ('A@伞架@下怎么有%风筝%？',), 'B🪁小梁说：「是我*落*的。」', 'B🪁小梁说：「是我*做*的。」'),
    ('peer', ('A我买了丝巾。', 'B@箱@里怎么有%丝巾%啊？'),
     'C是我*放*的。', 'C我*放*在五斗柜。'),
    ('peer', ('B我找不到我的护腕。', 'A@背篓@里有%护腕%！'),
     'C我*搁*的哦。', 'C我只*搁*在椅子边。'),
    ('peer', ('C你见到竹夹了吗？', 'B@蒸笼@里还有%竹夹%。'),
     'A我刚才*放*的。', 'A我刚才*放*在水池。'),
    ('gap', ('A@药柜@里怎么有%积木%？', 'B等我想想。', 'A哦。'),
     'B刚才我*搁*的。', 'B我*搁*在床头。'),
    ('gap', ('B@纸篓@里怎么有%画稿%？', 'A糟了。', 'B怎么啦？', 'A想起来了。'),
     'A是我*扔*的。', 'A是我*扔*到楼下的。'),
    ('gap', ('A@茶盘@上怎么有%羽毛%？', 'C谁知道呢。', 'B等等。'),
     'B我昨晚*放*的。', 'B我昨晚*放*在笔筒。'),
    ('zero', ('A🧷你把别针放在@针线盒@了吗？',), 'B*放*了啊。', 'B只*放*在桌角。'),
    ('zero', ('B还去@潮汐馆@吗？',), 'A周五才*去*。', 'A周五*去*盐田。'),
    ('zero', ('A🛰️我要把望远镜搬到@屋顶@。',), 'A刚*搬*完。', 'A我*搬*到院子了。'),
)

# A recurring conversation before the marked exchange. Never used as additional families.
CHAT = (
    'A雨停了没？', 'B雨小了。', 'A几点出门好呢？', 'B等一会吧。', 'A那我泡杯茶。',
    'B我先给邻居回个电话。', 'A怎么了？', 'B昨晚猫又跑丢了。', 'A黑猫吗？', 'B灰色的那只。',
    'A没戴项圈？', 'B戴了。', 'A我在楼道见过。', 'B什么时候呀？', 'A傍晚吧。',
    'B我过去看看。', 'A等会儿。', 'B嗯？', 'A我记错了，那是前天。', 'B唉。',
    'A要不问问看门的大叔。', 'B他刚才说：“猫去河边了。”', 'A附近在修路。', 'B我会小心的。',
    'A需要我帮忙吗？', 'B暂时不用。', 'A好的。', 'B听到声音了！', 'A在哪儿？', 'B就在自行车旁边。',
    'A没受伤吧？', 'B没有。', 'A太好了。', 'B我去叫邻居。', 'A等你。',
    'B回来啦。', 'A想吃点东西吗？', 'B吃过了。', 'A行。', 'B🐾', 'A你养过猫吗？',
    'B小时候养过。', 'A我也是。', 'B说起来还挺想念的。', 'A嗯嗯。', 'B我收拾一下。',
    'A忙完了？', 'B差不多了。',
)


def cases():
    for n, (group, context, yes, no) in enumerate(PAIRS):
        length = (0, 20, 50)[n % 3]
        prefix = CHAT[:length-len(context)-2] + ('B聊点别的吧。',) if length else ()
        for positive, reply in ((True, yes), (False, no)):
            turns, spans = [], {}
            for i, fragment in enumerate(prefix + context + (reply,)):
                text = fragment[1:]
                for mark in '@%*':
                    if mark not in text:
                        continue
                    before, word, _ = text.split(mark)
                    require(mark not in spans and word, 'empty or repeated annotation')
                    offset = len(re.sub(r'[@%*]', '', before).encode('utf-16-le')) // 2
                    spans[mark] = i, offset, offset + len(word.encode('utf-16-le')) // 2
                turns.append(dict(speaker=fragment[0], text=re.sub(r'[@%*]', '', text)))
                for mark, span in spans.items():
                    if span[0] == i:
                        require(surface(turns, span) == text.split(mark)[1], 'anchor drift')
            p, s, obj = spans['*'], spans['@'], spans.get('%')
            require(s[0] < p[0] == len(turns)-1 and (not length or len(turns) == length), 'timing')
            require((obj is None) == (group == 'zero') and
                    (not obj or (obj[0] == s[0] and obj[1] > s[2])), 'pair annotation')
            yield dict(group=group, family=f'{group}/{n % 3}', length=str(length or 'short'),
                       turns=turns, role='location', predicate=p, source=s, theme=obj, positive=positive)


def references():
    for subset in audit_perspective41.load_freeze()['groups'].values():
        for item in subset:
            yield dict(turns=[dict(speaker=s, text=t) for s, t in item['turns']])
    yield from blind43_data.load()
    yield from blind55.cases()
    yield from audit_history53.scenarios()
    yield from study.probes()
    for n, dense, edit in product((20, 50), (True, False), study.stress.EDITS):
        yield dict(turns=study.stress.scenario(n, dense, edit)[0])


def normalized(text):
    return ''.join(c for c in normalize('NFKC', text).casefold() if c.isalnum())


def overlap(train, dev, rows):
    previous = list(references())
    prior = train + dev + previous
    seen = {k for r in train + dev for k in fingerprints(r)}
    names = set()
    for r in prior:
        seen.add(next(fingerprints(r)))
        names.update(normalized(t['text']) for t in r['turns'])
    suffixes = {tuple(normalized(t['text']) for t in r['turns'][i:i+2])
                for r in prior for i in range(len(r['turns'])-1)}
    sources, families, masks = set(), Counter(), {}
    for r in rows:
        src, pred = r['source'], r['predicate']
        text = r['turns'][src[0]]['text']
        source = normalized(text)
        if r['positive']:
            require(source not in sources and source not in names, 'source overlap')
            sources.add(source)
        require((source, normalized(r['turns'][-1]['text'])) not in suffixes, 'pair overlap')
        roles = dict(location=src)
        if r['theme']:
            roles['theme'] = r['theme']
        marked = dict(turns=r['turns'], gold=dict(events=[dict(predicate=pred, roles=roles)]))
        keys = set(fingerprints(marked))
        require(keys.isdisjoint(seen), 'dialogue or masked overlap')
        seen.add(next(fingerprints(marked)))
        frame = list(fingerprints(marked))[1]
        require(masks.setdefault(frame, r['family']) == r['family'], 'cross-family overlap')
        families[r['family']] += 1
    require(len(sources) == len(families) and set(families.values()) == {2}, 'incomplete pairs')
    return dict(train=len(train), dev=len(dev), previous=len(previous), families=len(families),
                repeated_reply_rows=sum(normalized(r['turns'][-1]['text']) in names for r in rows))
