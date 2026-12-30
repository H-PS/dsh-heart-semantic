"""Turn-local dialogue acts on an immutable PAS projection. No sender or dispatcher.

Host input is the same complete, serialized journal as PasSession. The optional
runtime is the offline simulator. An observation never grants a capability.
"""
from __future__ import annotations

from hashlib import sha256
import json
import re

from s90_integrated.schema import utf16_offsets
from s90_lanes.affect.pas import PasSession
from s90_lanes.capability.runtime import Principal, Ticket, ToolRuntime
from s90_lanes.integration import attribution38
from s90_lanes.integration.views import _freeze


# These are conversational cues for a transparent contract baseline. No fitted
# language model or labeled natural dialogue corpus is available for this task.
_CUES = {
    "listen": re.compile(r"听我(?:说|讲|聊|倾诉)|陪我(?:聊|说)|想(?:说说|倾诉|吐槽)|听听就好"),
    "advise": re.compile(r"建议|出(?:个|点)?主意|怎么办|该怎么|如何是好|有什么办法|你觉得.{0,10}好"),
    "explain": re.compile(r"为什么|怎么回事|解释|什么意思|讲讲|说明一下|什么原因|怎么理解"),
    "draft": re.compile(r"起草|拟(?:一|个|份|封|稿)|代写|润色|帮我写|写(?:一?[封条段份篇]|个草稿)|怎么回(?:复)?"),
    "tool_request": re.compile(r"发送|发给|转给|代发|发出去|执行|运行|提交|下单|删除|预订|打开|查询|查一下|设置提醒"),
    "pause": re.compile(r"暂停|停一下|先停|等等|先等一等|先别动|取消操作|算了|不用继续|先不说了"),
}
_DIRECT = re.compile(
    r"^[^\w]*(?:现在|然后|接着|先|再)?(?:请|麻烦|帮我|帮忙|替我|给我)"
    r"(?:你|帮我|替我|直接|立即|马上|先|再|现在|\s)*(?:把(?P<object>.+))?$"
)
_UNRESOLVED = re.compile(r"(?:一下|一遍|一次|吧|啊|呢|它|这|那|个|件|条|他|她|\W)*")
_NEGATION = re.compile(r"(?:别|不用|不必|不要|不想|无需|禁止|暂缓|不准|先不|不能)(?:再|给我|你|帮我|替我|任何|直接|去|提|给|急着|做|执行|发|真的?去?|实际)?\s*$")
_DOUBT = re.compile(r"如果|假如|要是|假设|能否|可不可以|能不能|是不是|要不要|是否|也许|可能|[？?吗]|听说|据说|说过|叫我|让我|举(?:个|一)?例|比方说|仅作示例")
_DEFER = re.compile(
    r"(?:等(?:到)?|待)我(?:再|先)?(?:确认|同意|批准|点头|说可以|说好|看过|决定)"
    r"|(?:[之以]前|前|先)(?:请)?(?:先)?(?:问(?:一下|过)?我|征求我的?(?:同意|意见)|告诉我|通知我)"
)
_NEXT = re.compile(r"下(?:一[条句段行]|面)|接下来|以下|稍后发")
_TEXT_USE = re.compile(r"原话|原文|引[用文述]|示[例范]|例[句子]|反例|翻译|校对|转述|演示|(?:勿|别|禁止|不要)(?:执行|操作)")
_HEADER = re.compile(r"(?:原话|原文|引用|引文|示例|例句|反例)(?:如下|开始|是)?(?:[（(][^（）()]*[）)])?\s*[：:]\s*$")
_UNCLEAR = re.compile(r"处理一下|搞定|照办|看着办|弄一下|继续吧|就这样|照旧|帮个忙")
_PROHIBIT = re.compile(r"(?:别|不(?:要|必|用|准|能)?|禁止)(?:再|给我|帮我|替我|直接|去|真的|实际|急着)?(?:发|执行|提交|动手|操作|下单|运行|删除)")


def operation_id(scope, source, text):
    """Bind a host's simulator operation to the exact request, never to a text match alone."""
    payload = [scope, source["speaker"], source["id"], source["version"], text]
    return "turn_" + sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:40]


def _text_only_context(messages, sources):
    """Resolve one forward restriction using only the last visible same-speaker source."""
    for turn in range(len(sources) - 2, -1, -1):
        source = sources[turn]
        if source is None or source["speaker"] != sources[-1]["speaker"]:
            continue
        text = next(row["text"] for row in reversed(messages)
                    if all(row[key] == value for key, value in source.items()))
        words = "".join(text[cue.start:cue.end] if cue.kind != "quote" else " "
                        for cue in attribution38._cues(text, True, True, True))
        if _HEADER.search(words) or (_NEXT.search(words) and _TEXT_USE.search(words)):
            return dict(source=source, span=[turn, 0, utf16_offsets(text)[-1]])
        return None


def _acts(text, turn, links):
    offsets = utf16_offsets(text)
    reports = list(attribution38.report_ranges(text))
    reports.extend((start, end) for link in links for pos, start, end in [link["content"]] if pos == turn)
    evidence = []
    pending = []
    prohibited = False
    missing_target = False
    action_heads = set()
    for clause in attribution38._cues(text, True, True, True):
        if clause.kind not in ("text", "pivot", "live"):
            continue
        body = text[clause.start:clause.end]
        if any(offsets[clause.start] < hi and lo < offsets[clause.end] for lo, hi in reports):
            continue
        for gate in _DEFER.finditer(body):
            pending.append(dict(act="veto", span=[turn, offsets[clause.start + gate.start()],
                                                   offsets[clause.start + gate.end()]]))
        # A negative follow-up may repeat only the head of an earlier action.
        veto = _PROHIBIT.search(body)
        if veto is None and action_heads:
            veto = _NEGATION.search(body.rstrip("，。！？、,!?；;了 "))
            for at, char in enumerate(body):
                if char in action_heads and (negation := _NEGATION.search(body, max(0, at - 12), at)):
                    veto = negation
                    break
        if veto:
            prohibited = True
            evidence.append(dict(act="veto", span=[turn, offsets[clause.start + veto.start()],
                                                    offsets[clause.start + veto.end()]]))
        for act, pattern in _CUES.items():
            for match in pattern.finditer(body):
                before = body[:match.start()]
                if _NEGATION.search(before):
                    continue
                if act == "tool_request":
                    # Require the action to be the head of a direct request.
                    # A quoted, embedded or descriptive verb cannot qualify on its own.
                    directive = _DIRECT.fullmatch(before)
                    if directive is None:
                        continue
                    target = directive["object"] or body[match.end():]
                    missing_target |= bool(_UNRESOLVED.fullmatch(target))
                    action_heads.add(match[0][0])
                evidence.append(dict(act=act, span=[turn, offsets[clause.start + match.start()],
                                                     offsets[clause.start + match.end()]]))
    if action_heads and pending:
        prohibited = True
        evidence.extend(pending)
    evidence.sort(key=lambda item: item["span"])
    acts = list(dict.fromkeys(item["act"] for item in evidence if item["act"] != "veto"))
    # An explicit stop supersedes all other requests. A scoped prohibition
    # blocks only side effects, preserving a request for text or conversation.
    if "pause" in acts:
        return ["pause"], evidence, "interrupted"
    uncertain = bool(_DOUBT.search(text) or missing_target or reports or any(c in text for c in '“”「」『』"＂‘’'))
    if prohibited or "draft" in acts or uncertain:
        acts = [act for act in acts if act != "tool_request"]
    if not acts:
        if any(link["reason"] == "continuity_unknown" and link["content"][0] == turn for link in links):
            return ["clarify"], evidence, "continuity_unknown"
        if prohibited:
            return ["pause"], evidence, "prohibited"
        if uncertain or _UNCLEAR.search(text) or _CUES["tool_request"].search(text):
            return ["clarify"], evidence, "ambiguous"
        return ["listen"], evidence, "conversational_default"
    if "draft" in acts:
        return acts, evidence, "draft_only"
    if "tool_request" in acts:
        return acts, evidence, "separate_permission_required"
    return acts, evidence, "conversation"


class BehaviorSession:
    """One read-only projection per accepted turn. Discard projections on any new delivery."""

    def __init__(self, *, runtime=None, **pas_options):
        if runtime is not None and type(runtime) is not ToolRuntime:
            raise ValueError("expected the local simulator")
        self._runtime = runtime
        self._pas = PasSession(**pas_options)
        self._text_only_ids = set()

    def _observation(self, scope, source, text, ticket):
        if self._runtime is None or type(ticket) is not Ticket:
            return "unverified"
        if ticket.operation != operation_id(scope, source, text):
            return "wrong_request"
        try:
            principal = Principal(source["speaker"], scope)
            state = self._runtime.inspect_state(principal, ticket)
        except ValueError:
            return "unverified"
        if not state.current_plan or not state.active_grant:
            return "inactive"
        return state.receipt.status

    def begin(self, messages, *, activities, profiles, now_utc, ticket=None):
        view = self._pas.begin(messages, activities=activities, profiles=profiles, now_utc=now_utc)
        if view is None:
            return None
        pas = view["pas"]
        if not (view["healthy"] and view["authorized"] and pas["packet"]["status"] == "packed"):
            return None
        source = view["sources"][-1]
        turn = len(view["sources"]) - 1
        text = pas["current"]["text"]
        acts, evidence, reason = _acts(text, turn, view["report_links"])
        restriction = _text_only_context(messages, view["sources"])
        qualifiers = {}
        if source["id"] in self._text_only_ids:
            restriction = dict(source=None, span=None)
        if restriction:
            self._text_only_ids.add(source["id"])
            acts, reason = ["clarify"], "text_only_context"
            qualifiers["tool_restriction"] = restriction
        status = "not_requested"
        if "tool_request" in acts:
            status = self._observation(view["scope"], source, text, ticket)
        return _freeze(dict(schema="heart.behavior.shadow.v1", scope=view["scope"], source=source,
                            acts=acts, evidence=evidence, reason=reason, simulator_status=status,
                            receipt_scope="operation_only", parameters_verified=False,
                            execution_authorized=False, executed=False, shadow=view, **qualifiers))
