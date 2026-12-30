from __future__ import annotations

import re
from collections import deque
from typing import Any

from s90_integrated.schema import validate_turns

from .core import PRONOUNS, TIME_WORDS, build_result, is_quoted, span_to_text, status_for_text, u16_offsets
from .spans import select_intervals


TIME = re.compile("|".join(sorted(TIME_WORDS - {"后来"}, key=len, reverse=True)))
CLAUSE = re.compile(r"[，。！？；、,.!?;：:\n“”\"]")
MARKER = re.compile(r"因为|由于|正在|已经|没有|后来|如果|可能|大概|一起|随后|终于|因此|所以|结果|很快|慢慢|按时|认真|稍后|立刻|只好|仍然|是否|可以|[而将也又再才却但很还会不未请要没就都]")
CASES = {"把": "theme", "被": "actor", "给": "recipient", "向": "recipient", "在": "location", "从": "location", "用": "instrument", "因为": "cause", "由于": "cause"}
GOALS = {"在": "location", "进": "location", "到": "location", "去": "location", "上": "location", "给": "recipient", "成": "result"}
ANAPHORS = {"他", "她", "他们", "她们", "它", "它们", "自己"}
CLAUSE_PREDICATES = {"说", "听说", "问", "回答", "猜", "想到", "希望", "发现"}


def local_structural_mentions(text, turn, offsets, start, end, left, right):
    predicate = text[start:end]
    mentions = []

    def add(begin, stop, role, *, explicit=False, strength=0.9, trim_aspect=True):
        while begin < stop and (text[begin] in "了着过" or not text[begin].isalnum()):
            begin += 1
        while stop > begin and (trim_aspect and text[stop - 1] in "了着过吗呢" or not text[stop - 1].isalnum()):
            stop -= 1
        if begin >= stop or stop - begin > 20:
            return
        value = text[begin:stop]
        if value in CASES or MARKER.fullmatch(value):
            return
        mentions.append({
            "text": value, "span": [turn, offsets[begin], offsets[stop]], "hint_role": role,
            "strength": strength, "explicit": explicit, "side": "left" if begin < start else "right",
        })

    prefix = text[left:start]
    subject_role = "experiencer" if predicate in {"喜欢", "希望", "听说", "想到", "猜", "愿意", "感冒"} else "actor"
    if "被" in prefix or "因为" in prefix or "由于" in prefix:
        subject_role = "theme"
    cuts = []
    for match in TIME.finditer(text, left, start):
        add(*match.span(), "time", explicit=True)
        cuts.append((*match.span(), None))
    for match in MARKER.finditer(text, left, start):
        cuts.append((*match.span(), CASES.get(match.group())))
    for match in re.finditer(r"[把被在从用给向]", prefix):
        cuts.append((left + match.start(), left + match.end(), CASES[match.group()]))
    cursor, role = left, subject_role
    for begin, stop, next_role in sorted(cuts):
        if begin < cursor:
            continue
        add(cursor, begin, role, explicit=role != subject_role)
        cursor, role = stop, next_role or subject_role
    add(cursor, start, role, explicit=role != subject_role)

    if predicate in CLAUSE_PREDICATES:
        begin = end
        while begin < len(text) and text[begin] in "：:说“\"":
            begin += 1
        boundary = CLAUSE.search(text, begin)
        stop = boundary.start() if boundary else len(text)
        question = text.find("是否", begin, stop)
        if question > begin:
            add(begin, question, "recipient", explicit=True)
            begin = question
        if stop > right or begin != end:
            add(begin, stop, "theme", explicit=True, strength=0.98, trim_aspect=False)
    if not any(item["hint_role"] == "theme" for item in mentions):
        for item in list(mentions):
            if item["hint_role"] == "actor" and item["text"] not in PRONOUNS:
                mentions.append({**item, "hint_role": "theme", "strength": 0.43})

    tail = text[end:right]
    if tail.startswith("得"):
        return mentions
    goal = GOALS.get(predicate[-1]) if predicate not in {"找到", "收到", "想到", "带上"} else None
    time = TIME.search(text, end, right)
    if time and not text[end:time.start()].strip("了过着"):
        add(*time.span(), "time", explicit=True)
    elif goal:
        add(end, right, goal, explicit=True)
    else:
        marker = re.search(r"[给到进成]", tail)
        if marker and marker.start() > 0:
            add(end, end + marker.start(), "theme")
            add(end + marker.end(), right, GOALS[marker.group()], explicit=True)
        else:
            add(end, right, "theme")
    return mentions


def resolve_mentions(turns, history, turn, mentions, tail, use_history):
    recent = [item for item in reversed(history) if 0 < turn - item["span"][0] <= 4] if use_history else []
    resolved = []
    for mention in mentions:
        value = mention["text"]
        if value not in ANAPHORS:
            resolved.append(mention)
            continue
        roles = ("theme", "actor") if value.startswith("它") else ("actor", "experiencer", "recipient")
        links = [item for item in recent if item["role"] in roles]
        links.sort(key=lambda item: (turn - item["span"][0], roles.index(item["role"])))
        if not links:
            resolved.append({**mention, "unresolved": True})
        for rank, link in enumerate(links[:3]):
            resolved.append({**mention, "span": link["span"], "text": span_to_text(turns, link["span"]),
                             "side": "prior", "strength": 0.94 - 0.23 * rank, "explicit": True})
    roles = {item["hint_role"] for item in mentions if item["strength"] > 0.5}
    if "theme" not in roles and ("recipient" in roles or tail == "了"):
        theme = next((item for item in recent if item["role"] == "theme"), None)
        if theme:
            resolved.append({"span": theme["span"], "text": span_to_text(turns, theme["span"]),
                             "side": "prior", "hint_role": "theme", "strength": 0.74, "explicit": True})
    return resolved


def rank_arguments(model, predicate, context, mentions, route):
    possible = {}
    estimates = model.score_roles(predicate, context, mentions)
    for item, (role, score) in zip(mentions, estimates, strict=True):
        key = role, tuple(item["span"])
        if key in possible and possible[key]["confidence"] >= score:
            continue
        possible[key] = {
            "span": item["span"], "role": role, "confidence": score, "unresolved": item.get("unresolved", False),
            "evidence": ["d:char-role" if route == "D" else "e:role-prior", item["side"], item["hint_role"]],
        }
    selected = []
    for item in sorted(possible.values(), key=lambda candidate: -candidate["confidence"]):
        turn, start, end = item["span"]
        if item["confidence"] < 0.4:
            continue
        if any(other["role"] == item["role"] or (
                turn == other["span"][0] and start < other["span"][2] and other["span"][1] < end
        ) for other in selected):
            continue
        selected.append(item)
    return selected, list(possible.values())


def decode_events(model, turns, route, feature_family, threshold):
    turns = validate_turns(turns)
    proposals = model.predicate_candidates(turns)
    return decode_proposals(model, turns, route, feature_family, proposals, threshold)


def decode_proposals(model, turns, route, feature_family, proposals, threshold):
    selected = select_intervals(proposals, threshold)
    by_turn = [[] for _ in turns]
    for proposal in selected:
        by_turn[proposal["predicate"][0]].append(proposal)
    history = deque(maxlen=16)
    events, candidates, entities = [], [], {}
    for turn, utterance in enumerate(turns):
        text = utterance["text"]
        offsets = u16_offsets(text)
        reverse = {offset: index for index, offset in enumerate(offsets)}
        intervals = [(reverse[item["predicate"][1]], reverse[item["predicate"][2]]) for item in by_turn[turn]]
        for index, proposal in enumerate(by_turn[turn]):
            start, end = intervals[index]
            predicate = text[start:end]
            left = intervals[index - 1][1] if index else 0
            right = intervals[index + 1][0] if index + 1 < len(intervals) else len(text)
            left = max((match.end() for match in CLAUSE.finditer(text, left, start)), default=left)
            boundary = CLAUSE.search(text, end, right)
            if boundary:
                right = boundary.start()
            local = local_structural_mentions(text, turn, offsets, start, end, left, right)
            for mention in local:
                entities.setdefault(tuple(mention["span"]), {"id": f"{route}:m{len(entities)}", "kind": "mention",
                                                            "text": mention["text"], "span": mention["span"]})
            mentions = resolve_mentions(turns, history, turn, local, text[end:right], model.use_history)
            context = f"{text[max(0, start - 7):start]}[{predicate}]{text[end:end + 7]}"
            arguments, possible = rank_arguments(model, predicate, context, mentions, route)
            candidates.extend({"predicate": proposal["predicate"], **item} for item in possible)
            unresolved = any(item["unresolved"] for item in arguments)
            status = status_for_text(text, start, end)
            clause_prefix = CLAUSE.split(text[:start])[-1]
            source = "quotation" if is_quoted(text, start) else "reported" if "说" in clause_prefix else "speaker"
            if status == "asserted" and not unresolved and source == "speaker":
                history.extend(item for item in arguments if item["span"][0] == turn
                               and span_to_text(turns, item["span"]) not in PRONOUNS)
            events.append({**proposal, "arguments": arguments, "status": status, "unresolved": unresolved, "source": source})
    diagnostics: dict[str, Any] = {
        "route": route, "training_records": model.fitted_records, "feature_family": feature_family,
        "candidate_count": len(proposals), "use_history": model.use_history,
    }
    if route == "E":
        diagnostics["tokenizer"] = model.tokenizer
    return build_result(turns, events, proposals, candidates, diagnostics, f"research-{route.lower()}",
                        f"s90_lanes/research/{route}Model", list(entities.values()))
