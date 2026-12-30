"""Independent, clause-scoped evidence for speaker commitment."""

import re

from .lattice import HUMAN


REPORT = re.compile(r'听说|据说|据称|听闻|表示|提到|告诉(?:我|他|她|你)|声称|转述|听人说|说(?!到|起来)|写道|发消息(?:说)?|回复道|问(?:我|他|她)?(?=[：:“「"])')
NEGATION = re.compile('从未|从没|没有|没|未|不曾|并非|不是|(?<!特)别|不(?!仅|但|过|错|对|如|好意思)')
CONDITION = re.compile('假如|假设|倘若|如果|要是|万一|即使|只要|除非|一旦|假使|若是|要不然|要不是|的话')
SPLIT = re.compile(r'[。！？!?;；\n]|但是|不过|可是|然而|其实|换个话题')
SWITCH = re.compile('换个话题|换个事|换个问题|说点别的|另(?:外)?说一件事|聊点别的|话说回来|不说这个')
CORRECT = re.compile('不对|说错|搞错|记错|更正|不是.{1,10}[，,]?(?:而)?是|准确地说')
REQUEST = re.compile(r'请(?!假)|麻烦|帮我|帮忙|能否|可否|能不能|[吗么？?]|谁|怎么|何时|哪[个天儿]|是不是|有没有|了没|吧[。！!]*$|你先|记得要')
POSSIBLE = re.compile('可能|好像|或许|也许|大概|应该|似乎|估计|听起来|打算|计划|想要|准备|希望|明天|明早|明晚|下周|后天|将要|想|会|要|差点|差一点')


def inside_quote(prefix):
    for opening, closing in (('“', '”'), ('「', '」'), ('‘', '’')):
        if prefix.count(opening) > prefix.count(closing):
            return True
    return bool(prefix.count('"') % 2)


def scope(text, cue, previous_end=0):
    prefix = text[:cue.start]
    start = max([0] + [match.end() for pattern in (SPLIT, SWITCH) for match in pattern.finditer(prefix)])
    segment = prefix[start:]
    suffix = re.split(r'[。！？!?；;]', text[cue.end:], maxsplit=1)[0]
    left = re.split(r'[，,；;。！？!?]', prefix[max(start, previous_end):])[-1]
    in_quote = inside_quote(prefix)
    report = list(REPORT.finditer(prefix, 0 if in_quote else start))
    quoted = bool(in_quote or (report and not re.search('[”」’"]', prefix[report[-1].end():])))
    source = None
    if quoted and report:
        boundary = max([0] + [match.end() for match in SPLIT.finditer(prefix, 0, report[-1].start())])
        people = list(HUMAN.finditer(prefix, boundary, report[-1].start()))
        if people:
            source = people[-1].span()
    conditional = bool(CONDITION.search(segment) or suffix.startswith('的话'))
    negated = bool(NEGATION.search(REPORT.split(left)[-1])) and not re.search('不是没|并非不|不得不|有没有|是不是', left)
    question = bool(REQUEST.search(segment + ' ' + re.split('[。！!；;]', text[cue.end:], maxsplit=1)[0]))
    uncertain = bool(POSSIBLE.search(segment))
    status = ('not_asserted' if negated or quoted or conditional else 'unknown' if question
              else 'possible' if uncertain else 'asserted')
    return dict(negated=negated, quoted=quoted, hypothetical=conditional,
                factuality=status, source='reported' if quoted else 'speaker'), source
