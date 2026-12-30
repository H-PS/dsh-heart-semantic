"""Resolve speech acts, not identities, on the journal's existing clause lattice."""
import re

from . import attribution38


_RECORD = r"(?:一?[段条句封]?(?:话|文字|消息|短信|留言|语音|邮件|原话|原文|聊天记录|私信))"
_TRANSFER = re.compile(
    rf"(?:(?:转[发述]|转给|转来|转达|复述|摘录|引用|照抄|复制)(?:了)?(?:给)?(?:我|你|大家)?(?:的?{_RECORD})?"
    rf"|(?:发来|发给我|给我发|寄来|传来|收到|留给我|给我留|捎来)(?:了)?(?:的)?{_RECORD}"
    rf"|(?:说|讲|写|发|问|回复|回答|告诉我)(?:了)?(?:这么|这样)?{_RECORD})\Z"
)
_REFERENCE = r"(?:(?:刚才|刚刚|方才|之前|前面|上面|刚)?(?:上|前|那|这)一?[句段条](?:话|消息|文字)?|(?:刚才|刚刚|方才)的话)"
_VOICE = r"(?:[说写讲发]的|的?(?:原[话文句]|发言|留言|消息|台词|话))"
_ATTRIBUTION = re.compile(
    rf"{_REFERENCE}(?:(?:其实|就|才)?(?:是|来自|出自)(?P<owner>[\w·]{{1,16}}?){_VOICE}"
    rf"|(?:并?不是|并非)我(?:自己|本人)?{_VOICE})"
)
_EDIT = r"(?:[说写讲记打弄发]错|口误|笔误|有误|不对|不算|作废|搞错|撤回|收回)"
_REPAIR = re.compile(
    rf"(?:{_REFERENCE}(?:是)?(?:我(?:自己|本人)?)?(?:刚刚|刚才|刚)?{_EDIT}(?:了|的)?"
    rf"|我?(?:撤回|收回|更正)(?:了)?{_REFERENCE})"
)
_NEGATED = re.compile(r"(?:不|没|未|别|莫|不曾|没有|并非|不是|不用|不要)(?:再|去|想|曾|给我)?$")
_NON_ASSERTION = re.compile(r"如果|假如|假设|要是|倘若|万一|是不是|是否|可能|也许|要不要|[?？]")
_SUBJECT = re.compile(_REFERENCE)


def _kind(clause):
    if _NON_ASSERTION.search(clause):
        return None
    if clause.endswith(("：", ":")):
        body = clause[:-1].rstrip()
        match = _TRANSFER.search(body)
        if match and not _NEGATED.search(body[:match.start()]):
            return "head"
    body = clause.rstrip("，,。!！;；：:").rstrip()
    credit = _ATTRIBUTION.fullmatch(body)
    if credit and credit["owner"] not in ("我", "我自己", "我本人", "本人", "自己"):
        return "last"
    if _REPAIR.fullmatch(body):
        return "last"
    return None


def refine(text, cues, *, forward=True, backward=True):
    """Only extend ordinary, unquoted clauses; never turn an existing veto into a grant."""
    result = []
    index = 0
    while index < len(cues):
        cue = cues[index]
        index += 1
        if cue.kind == "text":
            body = text[cue.start:cue.end].strip()
            kind = _kind(body)
            if (backward and body.endswith(("，", ",")) and _SUBJECT.fullmatch(body[:-1])
                    and index < len(cues) and cues[index].kind == "text" and cues[index].indent is None):
                following = cues[index]
                if _kind(body[:-1] + text[following.start:following.end].strip()) == "last":
                    cue = cue._replace(end=following.end)
                    index += 1
                    kind = "last"
            if (kind == "head" and forward) or (kind == "last" and backward):
                cue = cue._replace(kind=kind)
        result.append(cue)
    return result


def local_edges(index, text, offsets, cues):
    """A same-delivery caption consumes its own sentence before any journal lookup."""
    for link in attribution38._links(text, cues=cues):
        origin = link.head or link.tail
        if origin and link.start < link.end:
            yield dict(reason="discourse_local", origin=(index, offsets[origin.start], offsets[origin.end]),
                       content=(index, offsets[link.start], offsets[link.end]))
