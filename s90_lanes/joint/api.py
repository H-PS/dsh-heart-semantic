"""Deterministic joint semantic decoding for the S90 lane contract.

The decoder keeps proposal coverage separate from event commitment. Predicate
and argument proposals are scored together, while attribution cues decide
whether an accepted frame is asserted, possible, not asserted or unresolved.
It is intentionally stdlib-only and never rewrites input text.
"""
from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Iterable

from s90_integrated.schema import (
    ROLES,
    SCHEMA,
    ContractError,
    confidence,
    provenance,
    validate_result,
    validate_span,
    validate_turns,
)
from s90_lanes.argument.spans import _predicate_span, _proposal_score

from .aspect import apply_aspect
from .scope import inside_open_quote, proposition_scope, report_details


ROUTE = "s90_lanes.joint"
COMMIT = "s90-joint-v4-claim-reference"
ARTIFACT = "joint/api.py"
PREDICATE_THRESHOLD = 0.50
ARGUMENT_THRESHOLD = 0.34
MAX_DERIVED_PREDICATES = 32
MAX_DERIVED_ARGUMENTS = 96

_PROV = provenance(ROUTE, commit=COMMIT, artifact=ARTIFACT, mode="primary")

_PREDICATE_TERMS = (
    "送给", "寄给", "发给", "交给", "告诉", "通知", "提醒", "解释",
    "喜欢", "讨厌", "相信", "担心", "害怕", "记得", "忘记", "完成",
    "打开", "关闭", "修好", "摔坏", "买", "卖", "吃", "喝", "看",
    "听", "读", "写", "做", "用", "拿", "放", "给", "送", "寄",
    "发", "交", "说", "问", "回答", "提到", "去", "来", "到", "回",
    "住", "在", "等", "见", "找", "帮", "学", "教", "安排", "取消",
    "准备", "打算", "计划", "希望", "开始", "继续", "停止", "发生",
    "下雨", "生病", "开会", "旅行", "搬家", "出生", "离开",
)
_PREDICATE_TERMS = tuple(sorted(_PREDICATE_TERMS, key=len, reverse=True))
_PLAN_TERMS = ("打算", "准备", "计划", "希望", "将要", "要去", "要买", "要做", "明天", "以后", "下周", "明年")
_DISCOURSE_SAY = ("说真的", "说实话", "说白了", "说起来", "说到底", "说句实话")
_IMPERATIVE_PREFIXES = ("请", "请你", "别", "不要", "勿", "莫", "赶紧", "快", "务必", "千万别", "千万不要")
_RHETORICAL_TERMS = ("难道", "谁会", "哪有", "怎么会", "岂不是", "岂能", "谁能")
_PUNCTUATION = "。！？!?；;\n"
_CLAUSE_PUNCTUATION = _PUNCTUATION + "，,：:"

_ROLE_EXPECTATIONS: dict[str, set[str]] = {
    "送给": {"actor", "theme", "recipient"},
    "寄给": {"actor", "theme", "recipient"},
    "发给": {"actor", "theme", "recipient"},
    "交给": {"actor", "theme", "recipient"},
    "给": {"actor", "theme", "recipient"},
    "送": {"actor", "theme", "recipient"},
    "寄": {"actor", "theme", "recipient"},
    "发": {"actor", "theme", "recipient"},
    "告诉": {"actor", "theme", "recipient"},
    "通知": {"actor", "theme", "recipient"},
    "提醒": {"actor", "theme", "recipient"},
    "解释": {"actor", "theme", "experiencer"},
    "喜欢": {"actor", "experiencer", "theme"},
    "讨厌": {"actor", "experiencer", "theme"},
    "相信": {"actor", "experiencer", "theme"},
    "担心": {"actor", "experiencer", "theme", "cause"},
    "害怕": {"actor", "experiencer", "theme", "cause"},
    "买": {"actor", "theme", "recipient", "location"},
    "卖": {"actor", "theme", "recipient", "location"},
    "吃": {"actor", "theme"},
    "喝": {"actor", "theme"},
    "看": {"actor", "theme", "location"},
    "听": {"actor", "theme", "location"},
    "读": {"actor", "theme"},
    "写": {"actor", "theme", "recipient"},
    "做": {"actor", "theme", "result"},
    "打开": {"actor", "theme"},
    "关闭": {"actor", "theme"},
    "修好": {"actor", "theme", "result"},
    "摔坏": {"actor", "theme", "result"},
    "去": {"actor", "location", "time"},
    "到": {"actor", "location", "time"},
    "回": {"actor", "location", "time"},
    "住": {"actor", "location", "time"},
    "在": {"actor", "location", "time"},
    "旅行": {"actor", "location", "time"},
    "开会": {"actor", "location", "time"},
    "搬家": {"actor", "location", "time"},
    "因为": {"cause", "result"},
    "导致": {"cause", "result"},
    "所以": {"cause", "result"},
}


def _finite_score(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    value = float(value)
    if not math.isfinite(value):
        return default
    if value > 1.0:
        value = 1.0 / (1.0 + math.exp(-value))
    return confidence(value, default)


def _u16_offsets(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    return offsets


def _py_to_span(turn: int, text: str, start: int, end: int) -> list[int]:
    offsets = _u16_offsets(text)
    return [turn, offsets[start], offsets[end]]


def _span_text(turns: list[dict[str, str]], span: Iterable[int]) -> str:
    turn, start, end = [int(value) for value in span]
    offsets = _u16_offsets(turns[turn]["text"])
    reverse = {value: index for index, value in enumerate(offsets)}
    return turns[turn]["text"][reverse[start]:reverse[end]]


def _is_valid_span(value: Any, turns: list[dict[str, str]]) -> list[int] | None:
    try:
        return validate_span(value, turns)
    except (ContractError, TypeError, ValueError):
        return None


def _clause_start(text: str, position: int) -> int:
    start = 0
    for marker in _CLAUSE_PUNCTUATION:
        found = text.rfind(marker, 0, position)
        if found >= start:
            start = found + 1
    return start


def _discourse_marker(text: str, start: int, end: int) -> bool:
    surface = text[start:end]
    return surface == "说" and any(marker in text[max(0, start - 2):min(len(text), end + 4)] for marker in _DISCOURSE_SAY)


def _surface_predicate(text: str, span: list[int]) -> str:
    offsets = _u16_offsets(text)
    reverse = {value: index for index, value in enumerate(offsets)}
    return text[reverse[span[1]]:reverse[span[2]]]


def _expected_roles(surface: str) -> set[str]:
    for term, roles in _ROLE_EXPECTATIONS.items():
        if term in surface:
            return set(roles)
    return {"actor", "theme"}


def _predicate_kind(surface: str) -> str:
    if surface in ("喜欢", "讨厌", "相信", "担心", "害怕"):
        return "state"
    if surface in ("准备", "打算", "计划", "希望"):
        return "modal"
    if surface in ("下雨", "生病", "发生"):
        return "state"
    return "explicit"


def _infer_predicate_candidates(turns: list[dict[str, str]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for turn_index, turn in enumerate(turns):
        text = turn["text"]
        for term in _PREDICATE_TERMS:
            cursor = 0
            while True:
                position = text.find(term, cursor)
                if position < 0:
                    break
                cursor = position + max(1, len(term))
                span = _py_to_span(turn_index, text, position, position + len(term))
                if term == "说" and _discourse_marker(text, position, position + len(term)):
                    score = 0.16
                    kind = "discourse"
                else:
                    score = 0.62 if len(term) > 1 else 0.54
                    kind = _predicate_kind(term)
                found.append({
                    "predicate": span,
                    "confidence": score,
                    "score": score,
                    "kind": kind,
                    "evidence": ["lexicon"],
                })
    found.sort(key=lambda item: (item["predicate"][0], item["predicate"][1], -item["confidence"]))
    return found[:MAX_DERIVED_PREDICATES]


def _normalise_predicates(turns: list[dict], candidates: list[dict], *,
                          rank_links: bool) -> tuple[list[dict], list[dict]]:
    """Keep proposal order and priors for link features, source order for events."""
    source = candidates if isinstance(candidates, list) else []
    if not source and not rank_links:
        source = _infer_predicate_candidates(turns)
    by_key: dict[tuple[int, int, int], dict[str, Any]] = {}
    seeds = []
    for raw in source:
        try:
            span = _predicate_span(raw, turns)
        except ContractError:
            if isinstance(raw, dict) and "span" in raw and "predicate" in raw:
                raise
            continue
        surface = _surface_predicate(turns[span[0]]["text"], span)
        kind = str(raw.get("kind", "explicit" if rank_links else _predicate_kind(surface)))
        evidence = list(raw.get("evidence") or [])
        raw_score = _finite_score(_proposal_score(raw), .42 if evidence else 0.)
        if rank_links:
            seeds.append(dict(span=span, score=raw_score, kind=kind, evidence=evidence))
        if surface == "说" and _discourse_marker(turns[span[0]]["text"], _u16_to_py(turns[span[0]]["text"], span[1]), _u16_to_py(turns[span[0]]["text"], span[2])):
            raw_score = min(raw_score, 0.16)
        item = by_key.get(tuple(span))
        if item is None or raw_score > item["confidence"]:
            by_key[tuple(span)] = {
                "predicate": span,
                "confidence": raw_score,
                "kind": kind,
                "lemma": str(raw.get("lemma", surface)),
                "evidence": evidence,
                "source": str(raw.get("source", "proposal")),
            }
    ordered = sorted(by_key.values(), key=lambda item: (item["predicate"][0], item["predicate"][1], item["predicate"][2]))
    return ordered, seeds


def _u16_to_py(text: str, value: int) -> int:
    offsets = _u16_offsets(text)
    try:
        return offsets.index(value)
    except ValueError as exc:
        raise ContractError(f"UTF-16 offset is not on a code-point boundary: {value}") from exc


def _noun_spans(turn_index: int, text: str, predicate_start: int, predicate_end: int) -> list[list[int]]:
    offsets = _u16_offsets(text)
    spans: list[list[int]] = []
    for match in re.finditer(r"[\u3400-\u9fffA-Za-z0-9][\u3400-\u9fffA-Za-z0-9·_-]{0,7}", text):
        if match.start() < predicate_end and match.end() > predicate_start:
            continue
        value = match.group(0)
        if value in {"明天", "今天", "昨天", "现在", "后来", "已经", "然后", "真的", "实话"}:
            continue
        spans.append([turn_index, offsets[match.start()], offsets[match.end()]])
    return spans


def _guess_role(surface: str, predicate_start: int, span: list[int], text: str) -> str:
    offsets = _u16_offsets(text)
    reverse = {value: index for index, value in enumerate(offsets)}
    arg_start = reverse[span[1]]
    arg_end = reverse[span[2]]
    if arg_end <= predicate_start:
        return "actor"
    before = text[max(0, arg_start - 2):arg_start]
    if before.endswith(("给", "向", "对")) and any(term in surface for term in ("送", "寄", "发", "交", "告诉", "通知")):
        return "recipient"
    if any(term in surface for term in ("去", "到", "回", "住", "在", "旅行", "开会", "搬家")):
        return "location"
    return "theme"


def _infer_argument_candidates(turns: list[dict[str, str]], predicates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for predicate in predicates:
        pspan = predicate["predicate"]
        text = turns[pspan[0]]["text"]
        start = _u16_to_py(text, pspan[1])
        end = _u16_to_py(text, pspan[2])
        terms = _noun_spans(pspan[0], text, start, end)
        local = [item for item in terms if abs(item[1] - pspan[1]) < 32 or item[1] < pspan[1]]
        for index, span in enumerate(local[:5]):
            role = _guess_role(_surface_predicate(text, pspan), start, span, text)
            output.append({
                "predicate": list(pspan), "role": role, "span": span,
                "confidence": 0.43 if index < 2 else 0.35,
                "evidence": ["local_chunk"],
            })
    return output[:MAX_DERIVED_ARGUMENTS]


def _argument_items(turns, source):
    """Validate coordinates before the link model slices UTF-16 or collects anchors."""
    for raw in source:
        if not isinstance(raw, dict) or not isinstance(raw.get("role"), str) or raw["role"] not in ROLES:
            continue
        pspan = _is_valid_span(raw.get("predicate"), turns)
        span = _is_valid_span(raw.get("span"), turns)
        if pspan is None or span is None or span[0] > pspan[0]:
            continue
        yield dict(predicate=pspan, role=raw["role"], span=span,
                   confidence=_finite_score(_proposal_score(raw)), evidence=list(raw.get("evidence") or []))


def _normalise_arguments(turns: list[dict[str, str]], argument_candidates: Any, predicates: list[dict[str, Any]], *, infer=True) -> list[dict[str, Any]]:
    source = argument_candidates if isinstance(argument_candidates, list) else []
    if not source and infer:
        source = _infer_argument_candidates(turns, predicates)
    predicate_keys = {tuple(item["predicate"]) for item in predicates}
    output: dict[tuple[tuple[int, int, int], str, tuple[int, int, int]], dict[str, Any]] = {}
    for item in _argument_items(turns, source):
        pspan = item["predicate"]
        if tuple(pspan) not in predicate_keys:
            predicates.append({
                "predicate": pspan, "confidence": min(item["confidence"], 0.48),
                "kind": "argument_recovered", "lemma": _surface_predicate(turns[pspan[0]]["text"], pspan),
                "evidence": ["argument_link"], "source": "argument",
            })
            predicate_keys.add(tuple(pspan))
        key = (tuple(pspan), item["role"], tuple(item["span"]))
        old = output.get(key)
        if old is None or item["confidence"] > old["confidence"]:
            output[key] = item
    predicates.sort(key=lambda item: (item["predicate"][0], item["predicate"][1], item["predicate"][2]))
    return sorted(output.values(), key=lambda item: (tuple(item["predicate"]), item["role"], tuple(item["span"])))


def _factuality(turns: list[dict[str, str]], predicate: list[int], context_info: dict[str, Any] | None,
                *, contrast_targets=None) -> dict[str, Any]:
    text = turns[predicate[0]]["text"]
    start = _u16_to_py(text, predicate[1])
    end = _u16_to_py(text, predicate[2])
    surface = text[start:end]
    prefix = text[_clause_start(text, start):start]
    suffix = re.split(r"[。！？!?；;，,：:\n]", text[end:], maxsplit=1)
    clause = prefix + surface + suffix[0]
    punctuation = text[end + len(suffix[0]):end + len(suffix[0]) + 1]
    scope = proposition_scope(turns, predicate, contrast_targets=contrast_targets)
    evidence = scope["evidence"]
    quoted, reporting, source_span = report_details(turns, evidence["quoted"])
    hypothetical = [_span_text(turns, span) for span in evidence["hypothetical"]]
    negation = [_span_text(turns, span) for span in evidence["negated"]]
    double_negative = scope["double_negation"]
    plan_cues = [term for term in _PLAN_TERMS if term in prefix]
    question = "吗" in clause or punctuation in ("?", "？")
    rhetorical = question and any(term in prefix for term in _RHETORICAL_TERMS)
    imperative = clause.startswith(_IMPERATIVE_PREFIXES)
    if surface in _PLAN_TERMS:
        plan_cues = []
    if scope.get("contrast") == "qualified":
        factuality, reason = "unknown", "qualified_denial"
    elif scope.get("contrast") == "nested":
        factuality, reason = "unknown", "nested_negation"
    elif rhetorical:
        factuality, reason = "not_asserted", "rhetorical_negation"
    elif scope["negated"]:
        factuality, reason = "not_asserted", "negation"
    elif imperative:
        factuality, reason = "not_asserted", "imperative"
    elif hypothetical:
        factuality, reason = "possible", "hypothesis"
    elif plan_cues:
        factuality, reason = "possible", "future_plan"
    elif scope["quoted"]:
        factuality, reason = "unknown", "reported_source"
    elif question:
        factuality, reason = "unknown", "question"
    else:
        factuality, reason = "asserted", "double_negation_resolved" if double_negative else "speaker_assertion"
    source = "quoted_other" if quoted else "reported_other" if reporting else "speaker"
    trusted = set()
    if isinstance(context_info, dict):
        trusted.update(str(item) for item in (context_info.get("trusted_speakers") or []))
        trusted.update(str(item) for item in (context_info.get("credible_sources") or []))
    speaker = turns[predicate[0]]["speaker"]
    if speaker in trusted and source == "speaker":
        source = "trusted_speaker"
    unresolved = scope["quoted"] or factuality in {"possible", "unknown"} or rhetorical
    decision = {
        "factuality": factuality,
        "source": source,
        "source_span": source_span,
        "unresolved": unresolved,
        "memory_eligible": factuality == "asserted" and not unresolved,
        "scope": scope,
        "cues": {
            "negation": negation,
            "double_negation": double_negative,
            "reporting": reporting,
            "hypothesis": hypothetical,
            "plan": plan_cues,
            "imperative": imperative,
            "rhetorical": rhetorical,
            "question": question,
            "quote": quoted,
        },
        "reason": reason,
    }
    if _tracked(context_info):
        apply_aspect(turns, predicate, decision)
    return decision


def _tracked(context):
    return isinstance(context, dict) and ("events" in context or "revisions" in context)


def _speech_edits(turns):
    from s90_lanes.crossturn.repairs import speech_edit

    return {turn: edit for turn in range(len(turns)) if (edit := speech_edit(turns, turn))}


def _revision_index(turns, context, edits=None):
    """Keep traceable revisions after event eviction. Ignore turn-wide statuses."""
    if not isinstance(context, dict):
        return {}
    if edits is None:
        edits = _speech_edits(turns)
    revisions = {}
    segments = context.get("segments")
    rows = context.get("revisions")
    if not isinstance(rows, list):
        # Incremental snapshots retain per-event revisions until eviction.
        rows = []
        events = context.get("events")
        for event in events if isinstance(events, list) else ():
            if isinstance(event, dict) and isinstance(event.get("revisions"), list):
                rows.extend(dict(row, predicate=event.get("predicate")) for row in event["revisions"]
                            if isinstance(row, dict))
    for row in rows:
        if not isinstance(row, dict) or row.get("type") not in ("cancel", "correction"):
            continue
        predicate = _is_valid_span(row.get("predicate"), turns)
        span = _is_valid_span(row.get("span"), turns)
        if not predicate or not span or span[0] < predicate[0] or row.get("turn") != span[0]:
            continue
        if turns[predicate[0]]["speaker"] != turns[span[0]]["speaker"]:
            continue
        from s90_lanes.crossturn.controls import HORIZON, cancellation, correction, match_object
        if span[0] - predicate[0] >= HORIZON:
            continue
        target = obj = None
        edit = edits.get(span[0])
        if span[0] == predicate[0] and (not edit or edit.kind != 'inline'):
            continue
        words = _span_text(turns, span)
        if edit:
            if row["type"] != "correction" or span != edit.evidence(span[0], turns[span[0]]["text"]):
                continue
            strategy, obj = edit.kind, edit.topic
            if not obj and not edit.accepts(turns, predicate):
                continue
        elif row["type"] == "cancel":
            strategy, obj = cancellation(turns, span[0])
        else:
            strategy = correction(turns[span[0]]["text"])
        if strategy == "unbound":
            continue
        if obj:
            link = row.get("target")
            original = _is_valid_span(link.get("original"), turns) if isinstance(link, dict) else None
            if not original or original[0] != predicate[0]:
                continue
            target = (edit.reference.link(turns, span[0], predicate, original) if edit and edit.reference
                      else match_object(turns, span[0], obj, original))
            if not target or link != target:
                continue
        elif "target" in row:
            continue
        if segments is not None and (not isinstance(segments, list) or len(segments) != len(turns)
                                     or (not target and segments[predicate[0]] != segments[span[0]])):
            continue
        # The tracker may also nominate an event on simple time mentions
        # or an unrelated cancellation. Block eligibility on ambiguous links,
        # but only explicit controls can withdraw the prior proposition.
        marker = re.search(r"算了|取消|撤销|作废|不用了|不想?去了|别去了" if row["type"] == "cancel"
                           else r"更正|纠正|我说的是|不是.{1,16}[，,；;。]?\s*是", words)
        confirmed = edit is not None
        if not edit and marker and not re.search(r"[?？]|吗", words):
            relative = _py_to_span(span[0], words, marker.start(), marker.end())
            cue = [span[0], span[1] + relative[1], span[1] + relative[2]]
            scope = proposition_scope(turns, cue)
            # Initial 不/别 can be part of the control itself. An external
            # negative operator ("没取消") prevents its application.
            outer_negation = any(op[1] < cue[1] for op in scope["evidence"]["negated"])
            confirmed = not (scope["quoted"] or scope["hypothetical"] or outer_negation)
            if row["type"] == "cancel" and not target and words[marker.end():].strip("了吧啊。，！. ,!"):
                confirmed = False
        if row.get("pending") or strategy == "uncertain" or (edit and edit.pending):
            confirmed = False
        revision = dict(type=row["type"], span=span, confirmed=confirmed)
        if target:
            revision["target"] = target
        if confirmed or not revisions.get(tuple(predicate), {}).get("confirmed"):
            revisions[tuple(predicate)] = revision
    return revisions


def _personal_subject(turns, predicate, span, double_negative):
    """Require a direct first-person relation in the same clause."""
    if span[0] != predicate[0] or span[2] > predicate[1] or _span_text(turns, span) != "我":
        return False
    raw = turns[span[0]]["text"].encode("utf-16-le")
    before = raw[:2 * span[1]].decode("utf-16-le")
    gap = raw[2 * span[2]:2 * predicate[1]].decode("utf-16-le")
    if (before.endswith(("对", "让", "给", "替", "请", "叫", "跟")) or gap.startswith(("的", "们"))
            or any(c in gap for c in _CLAUSE_PUNCTUATION)
            or re.search(r"因为|由于|听说|但|却|而是", gap)
            or (not double_negative and re.search(r"没|不|未", gap))):
        return False
    return not inside_open_quote(before) and not proposition_scope(turns, span)["quoted"]


def _dialogue_policy(turns, predicate, selected, factual, revision):
    """Tracked dialogue concerns the speaker's own actual experiences.

    Standalone joint callers use the original claim-level taxonomy and may
    mark a third-party fact eligible. With a tracker, quotes and conditions
    make no claim of actuality. Retain the finer taxonomy in attribution.
    Tracker candidates can restrict eligibility, never grant it.
    """
    scope = factual["scope"]
    if scope["quoted"]:
        factual["source"] = "reported"
    if scope["quoted"] or scope["hypothetical"]:
        factual["factuality"] = "not_asserted"
        factual["memory_eligible"] = False
    elif factual["reason"] == "future_plan" and factual["cues"]["question"]:
        factual.update(factuality="unknown", reason="question")
    if revision:
        factual["memory_eligible"] = False
        if revision["confirmed"]:
            factual["factuality"] = "not_asserted"
            factual["reason"] = "prior_" + revision["type"]
    if not factual["memory_eligible"]:
        return
    if any(argument["span"][0] != predicate[0] for argument in selected):
        factual["memory_eligible"] = False
        factual["unresolved"] = True
        return
    subjects = [a for a in selected if a["role"] in {"actor", "experiencer"}]
    local_subject = bool(subjects) and all(
        _personal_subject(turns, predicate, a["span"], scope["double_negation"]) for a in subjects)
    if not local_subject:
        factual["memory_eligible"] = False


def _argument_score(predicate_surface: str, argument: dict[str, Any], turns: list[dict[str, str]]) -> float:
    expected = _expected_roles(predicate_surface)
    score = argument["confidence"]
    if argument["role"] in expected:
        score += 0.22
    else:
        score -= 0.12
    if argument["span"][0] <= argument["predicate"][0]:
        score += 0.04
    if argument["role"] in {"time", "location"}:
        value = _span_text(turns, argument["span"])
        if argument["role"] == "time" and any(marker in value for marker in ("年", "月", "日", "天", "周", "点", "刚才", "后来")):
            score += 0.12
        if argument["role"] == "location" and any(marker in value for marker in ("家", "店", "北京", "上海", "广州", "学校", "公司", "公园", "里", "外")):
            score += 0.10
    return max(0.0, min(1.0, score))


def _select_arguments(turns: list[dict[str, str]], predicate: dict[str, Any], arguments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    pkey = tuple(predicate["predicate"])
    surface = _surface_predicate(turns[pkey[0]]["text"], predicate["predicate"])
    by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for argument in arguments:
        if tuple(argument["predicate"]) != pkey:
            continue
        scored = dict(argument)
        scored["joint_score"] = _argument_score(surface, argument, turns)
        by_role[argument["role"]].append(scored)
    selected: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    conflicts: list[str] = []
    for role, options in by_role.items():
        unique: dict[tuple[int, int, int], dict[str, Any]] = {}
        for option in options:
            key = tuple(option["span"])
            old = unique.get(key)
            if old is None or option["joint_score"] > old["joint_score"]:
                if old is not None:
                    rejected.append(old)
                unique[key] = option
            else:
                rejected.append(option)
        options = sorted(unique.values(), key=lambda item: (-item["joint_score"], tuple(item["span"])))
        if not options:
            continue
        best = options[0]
        if best["joint_score"] >= ARGUMENT_THRESHOLD:
            selected.append(best)
        else:
            rejected.extend(options)
        if len(options) > 1:
            conflicts.append(role)
            for loser in options[1:]:
                rejected.append(loser)
    expected = _expected_roles(surface)
    by_span: dict[tuple[int, int, int], list[dict[str, Any]]] = defaultdict(list)
    for option in selected:
        by_span[tuple(option["span"])].append(option)
    kept: list[dict[str, Any]] = []
    for span, options in by_span.items():
        if len(options) == 1:
            kept.extend(options)
            continue
        ranked = sorted(options, key=lambda item: (item["role"] in expected, item["joint_score"]), reverse=True)
        winner = ranked[0]
        kept.append(winner)
        rejected.extend(ranked[1:])
        if len(ranked) > 1 and (ranked[0]["role"] in expected) == (ranked[1]["role"] in expected):
            conflicts.append("span_role")
    selected = kept
    selected.sort(key=lambda item: (item["role"], tuple(item["span"])))
    return selected, rejected, conflicts


def _frame_confidence(predicate: dict[str, Any], selected: list[dict[str, Any]], rejected: list[dict[str, Any]]) -> float:
    pred_score = predicate["confidence"]
    if selected:
        arg_support = sum(item["joint_score"] for item in selected) / len(selected)
        support = 0.68 * pred_score + 0.32 * arg_support
    else:
        support = 0.82 * pred_score
    if rejected and selected:
        competitors = sum("rank:role-v3" not in a.get("evidence", ()) or a["joint_score"] > 0.5
                          for a in rejected)
        support -= min(0.10, 0.02 * competitors)
    return max(0.0, min(1.0, support))


def _entity_kind(role: str) -> str:
    if role in {"time"}:
        return "time"
    if role in {"location"}:
        return "location"
    if role in {"actor", "experiencer", "recipient"}:
        return "person_or_entity"
    return "thing"


def bind_roles(turns: list[dict], candidates: list[dict] | None = None) -> dict:
    """Bind B-aligned roles in one pass over raw speaker/text turns.

    Omit candidates to use the original per-turn B proposal budget. A list
    supplies the entire predicate pool, including alternatives. Accepts
    span/score, predicate/confidence or predicate/prob. Aliases must agree.
    Each entry has a unique [turn, start, end] span (half-open UTF-16
    offsets), a score in [0, 1], a kind (default "explicit") and evidence
    strings (default []). An empty list yields no events. Invalid inputs
    raise ContractError.

    Returns a fresh heart.semantic.v1 result. Read events[].arguments or
    triples for selected bindings and argument_candidates for proposals.
    Candidate alignment and argument antecedent retain the source spans.
    Neither input is mutated. No history or memory is written.
    """
    # Keep the evidence models out of imports of the ordinary joint decoder.
    from .evidence import decode_aligned

    return decode_aligned(turns, candidates=candidates)


def decode(
    turns: list[dict],
    candidates: list[dict],
    argument_candidates: list[dict],
    context_info: dict | None = None,
    *,
    rank_links: bool = False,
    bind_slots: bool = True,
    state_subjects: bool = False,
    subject_types: bool = False,
    history_transfer: str | None = None,
    contrastive_negation: bool = False,
    modality: str | None = None,
    **kw: Any,
) -> dict:
    """Decode stage proposals or semantic candidate lists into a fresh S90 result.

    With rank_links, supply the tracker's context and the complete predicate
    pool. Only the standalone decoder derives proposals from an empty pool.
    """
    clean_turns = validate_turns(turns)
    predicates, seeds = _normalise_predicates(clean_turns, candidates, rank_links=rank_links)
    if type(state_subjects) is not bool or (state_subjects and not rank_links):
        raise ContractError("state subjects require the link decoder")
    if type(subject_types) is not bool or (subject_types and not state_subjects):
        raise ContractError("subject types require state subjects")
    if history_transfer is not None and (
            history_transfer not in ("guard", "postposition") or not subject_types or not _tracked(context_info)):
        raise ContractError("history transfer requires tracked typed links")
    if type(contrastive_negation) is not bool or (contrastive_negation and history_transfer != "postposition"):
        raise ContractError("contrastive negation requires the transfer experiment")
    if modality is not None:
        from . import modality as operators
        if type(modality) is not str or modality not in operators.POLICIES or not contrastive_negation:
            raise ContractError("invalid modality policy")
    positions = None
    if contrastive_negation:
        from . import contrast
        positions = contrast.targets(seeds)
    if rank_links:
        from s90_lanes.argument.link import refine, select_links
        options = {}
        if state_subjects:
            from s90_lanes.argument.subject import state_diagnostics, state_model
            # Keep all positive rivals visible to the conflict and attribution gates.
            options["state_model"] = state_model()
        if subject_types:
            from s90_lanes.argument import subject_type
            options["extra_states"] = subject_type.extra_states(clean_turns, seeds, subject_type.load_model())
        if history_transfer is not None:
            from s90_lanes.argument import transfer57, transfer_audit
            refine = transfer57.refine
            options["arm"] = history_transfer
        links = list(_argument_items(clean_turns, argument_candidates))
        argument_candidates = refine(clean_turns, seeds, links, context_info, **options)
    arguments = _normalise_arguments(clean_turns, argument_candidates, predicates, infer=not rank_links)
    by_predicate = defaultdict(list)
    for argument in arguments:
        by_predicate[tuple(argument["predicate"])].append(argument)
    output_candidates: list[dict[str, Any]] = []
    for item in predicates:
        output_candidates.append({
            "predicate": list(item["predicate"]),
            "evidence": list(item.get("evidence") or []),
            "status": "candidate",
            "confidence": confidence(item["confidence"]),
            "kind": item.get("kind", "explicit"),
            "provenance": dict(_PROV),
        })
    output_argument_candidates: list[dict[str, Any]] = []
    for item in arguments:
        output_argument_candidates.append({
            "predicate": list(item["predicate"]),
            "role": item["role"],
            "span": list(item["span"]),
            "status": "candidate",
            "confidence": confidence(item["confidence"]),
            "evidence": list(item.get("evidence") or []),
            "provenance": dict(_PROV),
        })
    events: list[dict[str, Any]] = []
    triples: list[dict[str, Any]] = []
    entities: dict[tuple[int, int, int], dict[str, Any]] = {}
    diagnostics: dict[str, Any] = {
        "route": ROUTE,
        "mode": "primary",
        "source_commit": COMMIT,
        "thresholds": {"predicate": PREDICATE_THRESHOLD, "argument": .5 if rank_links else ARGUMENT_THRESHOLD},
        "role_decoder": "rank:role-v3" if rank_links else "joint",
        "predicate_proposals": len(predicates),
        "argument_proposals": len(arguments),
        "rejected_predicates": [],
        "role_conflicts": [],
        "frame_conflicts": [],
        "factuality": defaultdict(int),
        "memory_eligible_events": 0,
        "kw": sorted(str(key) for key in kw),
    }
    if state_subjects:
        diagnostics["state_subjects"] = state_diagnostics(arguments)
    if subject_types:
        diagnostics["subject_types"] = subject_type.diagnostics(arguments)
    tracked = _tracked(context_info)
    edits = _speech_edits(clean_turns) if tracked else {}
    revisions = _revision_index(clean_turns, context_info, edits)
    diagnostics["eligibility_scope"] = "speaker_experience" if tracked else "claim"
    for index, predicate in enumerate(predicates):
        options = by_predicate[tuple(predicate["predicate"])]
        turn, start, _ = predicate["predicate"]
        edit = edits.get(turn)
        if edit and start >= edit.cue_end:
            options = [argument for argument in options
                       if argument["span"][0] != turn or argument["span"][1] >= edit.cue_end]
        if rank_links:
            selected, rejected, role_conflicts = select_links(predicate, options)
        else:
            selected, rejected, role_conflicts = _select_arguments(clean_turns, predicate, options)
        frame_confidence = _frame_confidence(predicate, selected, rejected)
        if predicate["confidence"] < PREDICATE_THRESHOLD or frame_confidence < PREDICATE_THRESHOLD:
            diagnostics["rejected_predicates"].append({
                "predicate": list(predicate["predicate"]),
                "confidence": round(frame_confidence, 6),
                "reason": "below_joint_threshold",
            })
            continue
        factual = _factuality(clean_turns, predicate["predicate"], context_info, contrast_targets=positions)
        if history_transfer is not None:
            weak = transfer57.requires_support(predicate, options, selected)
            factual = transfer57.guard_claim(factual, weak)
        scope = factual["scope"]
        if factual["reason"] == "adverbial_context":
            diagnostics["rejected_predicates"].append({
                "predicate": list(predicate["predicate"]), "reason": factual["reason"],
                "confidence": round(frame_confidence, 6), "evidence": scope["evidence"]["aspect"],
            })
            continue
        if modality is not None:
            operators.restrict(clean_turns, predicate["predicate"], factual, modality)
        attribution = dict(cues=factual["cues"], evidence=scope["evidence"],
                           claim_source=factual["source"], claim_factuality=factual["factuality"])
        if "contrast" in scope:
            attribution["contrast"] = scope["contrast"]
        revision = revisions.get(tuple(predicate["predicate"]))
        if revision and revision.get("target"):
            # A topic string alone cannot withdraw a different frame in the same turn.
            original = revision["target"]["original"]
            if not any(a["role"] in {"theme", "location"} and a["span"] == original for a in options):
                revision = None
            elif not any(a["role"] in {"theme", "location"} and a["span"] == original for a in selected):
                revision = dict(revision, confirmed=False)
        if tracked:
            _dialogue_policy(clean_turns, predicate["predicate"], selected, factual, revision)
            if edit and edit.covers(predicate['predicate']):
                factual["memory_eligible"] = False
        conflict_roles = list(role_conflicts)
        if {item["role"] for item in selected} & {"time", "location"} and len(selected) > 1:
            time_values = {tuple(item["span"]) for item in selected if item["role"] == "time"}
            location_values = {tuple(item["span"]) for item in selected if item["role"] == "location"}
            if len(time_values) > 1 or len(location_values) > 1:
                conflict_roles.append("frame_time_location")
        if conflict_roles:
            diagnostics["role_conflicts"].append({"predicate": list(predicate["predicate"]), "roles": conflict_roles})
            factual["unresolved"] = True
            factual["memory_eligible"] = False
        status = "unknown" if factual["unresolved"] else factual["factuality"]
        event_id = f"joint:e{index}"
        arguments_out: list[dict[str, Any]] = []
        for argument in selected:
            arg_status = "asserted" if status == "asserted" and not factual["unresolved"] else status
            arg = {
                "role": argument["role"],
                "span": list(argument["span"]),
                "status": arg_status,
                "confidence": confidence(argument["joint_score"]),
                "provenance": dict(_PROV),
            }
            arguments_out.append(arg)
            triples.append({
                "predicate": list(predicate["predicate"]),
                "role": argument["role"],
                "span": list(argument["span"]),
                "confidence": confidence(argument["joint_score"]),
                "provenance": dict(_PROV),
            })
            ekey = tuple(argument["span"])
            if ekey not in entities:
                entities[ekey] = {
                    "id": f"joint:m{len(entities)}",
                    "text": _span_text(clean_turns, argument["span"]),
                    "kind": _entity_kind(argument["role"]),
                    "span": list(argument["span"]),
                    "status": arg_status,
                    "confidence": confidence(argument["joint_score"]),
                    "provenance": dict(_PROV),
                }
        event = {
            "id": event_id,
            "predicate": list(predicate["predicate"]),
            "lemma": predicate.get("lemma", _surface_predicate(clean_turns[predicate["predicate"][0]]["text"], predicate["predicate"])),
            "kind": predicate.get("kind", "explicit"),
            "arguments": arguments_out,
            "factuality": factual["factuality"],
            "status": status,
            "confidence": confidence(frame_confidence),
            "memory_eligible": bool(factual["memory_eligible"]),
            "unresolved": bool(factual["unresolved"]),
            "source": factual["source"],
            "provenance": dict(_PROV),
            "negated": scope["negated"],
            "quoted": scope["quoted"],
            "hypothetical": scope["hypothetical"],
            "attribution": dict(attribution, reason=factual["reason"]),
        }
        if not rank_links:
            # Standalone callers still use the legacy list. The engine exports one representation.
            event["roles"] = [dict(argument) for argument in arguments_out]
        if factual["source_span"] is not None:
            event["source_span"] = factual["source_span"]
        if revision:
            event["revision_provenance"] = revision
            if revision["confirmed"]:
                event["retracted" if revision["type"] == "correction" else "cancelled"] = True
        events.append(event)
        diagnostics["factuality"][status] += 1
        if event["memory_eligible"]:
            diagnostics["memory_eligible_events"] += 1
        if "frame_time_location" in conflict_roles:
            diagnostics["frame_conflicts"].append({"predicate": list(predicate["predicate"]), "kind": "time_location"})
    diagnostics["factuality"] = dict(diagnostics["factuality"])
    event_confidences = {tuple(event["predicate"]): event["confidence"] for event in events}
    boosts = []
    for candidate in output_candidates:
        joint_confidence = event_confidences.get(tuple(candidate["predicate"]))
        if joint_confidence is not None and joint_confidence > candidate["confidence"]:
            old_confidence = candidate["confidence"]
            candidate["confidence"] = confidence(joint_confidence)
            boosts.append({
                "predicate": list(candidate["predicate"]),
                "from": round(old_confidence, 6),
                "to": round(candidate["confidence"], 6),
                "reason": "argument_role_support",
            })
    diagnostics["joint_candidate_boosts"] = boosts
    if history_transfer is not None:
        diagnostics["history_transfer"] = transfer_audit.summary(history_transfer, arguments, events)
    if contrastive_negation:
        diagnostics["contrastive_negation"] = contrast.summary(events)
    if modality is not None:
        diagnostics["modality"] = operators.summary(events, modality)
    diagnostics["accepted_events"] = len(events)
    diagnostics["candidate_only_count"] = len(diagnostics["rejected_predicates"])
    result = {
        "schema": SCHEMA,
        "events": events,
        "candidates": output_candidates,
        "argument_candidates": output_argument_candidates,
        "entities": list(entities.values()),
        "triples": triples,
        "diagnostics": diagnostics,
    }
    if (rank_links and bind_slots and not state_subjects and tracked and "segments" in context_info
            and any("rank:competition" in seed["evidence"] for seed in seeds)):
        from s90_lanes.integration.bindings import _bind_selected

        _bind_selected(clean_turns, result, seeds, links, context_info["segments"])
    return validate_result(result, clean_turns)


__all__ = ["bind_roles", "decode"]
