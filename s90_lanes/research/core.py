from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from s90_integrated.schema import SCHEMA, confidence, provenance, validate_result, validate_span, validate_turns

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data" / "devset.jsonl"
ROLES = ("actor", "theme", "experiencer", "time", "location", "instrument", "cause", "result", "recipient")
PRONOUNS = {"我", "你", "他", "她", "它", "我们", "你们", "他们", "她们", "大家", "自己"}
TIME_WORDS = {"今天", "明天", "昨天", "昨晚", "今晚", "下午", "晚上", "周一", "周二", "周三", "周四", "周五", "周末", "一天", "几天后", "后来"}
PUNCT = set("，。！？；：,.!?;:、()（）[]【】\"“”‘’")


def u16_offsets(text: str) -> list[int]:
    result = [0]
    for char in text:
        result.append(result[-1] + (2 if ord(char) > 0xFFFF else 1))
    return result


def cp_to_span(turn: int, text: str, start: int, end: int) -> list[int]:
    offsets = u16_offsets(text)
    return [turn, offsets[start], offsets[end]]


def span_to_text(turns: list[dict[str, str]], span: list[int]) -> str:
    text = turns[span[0]]["text"]
    offsets = u16_offsets(text)
    reverse = {offset: index for index, offset in enumerate(offsets)}
    return text[reverse[span[1]]:reverse[span[2]]]


def find_text_span(turns: list[dict[str, str]], turn: int, value: str, occurrence: int = 0) -> list[int] | None:
    if not isinstance(value, str) or not value or not (0 <= turn < len(turns)) or occurrence < 0:
        return None
    text = turns[turn]["text"]
    start = -1
    for _ in range(occurrence + 1):
        start = text.find(value, start + 1)
        if start < 0:
            return None
    return cp_to_span(turn, text, start, start + len(value))


def load_records(path: Path = DATA_PATH) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                row = json.loads(line)
                row["_line"] = line_no
                records.append(row)
    return records


def resolve_annotation(turns: list[dict[str, str]], annotation: dict[str, Any]) -> list[int] | None:
    return find_text_span(turns, int(annotation["turn"]), str(annotation.get("text", "")), int(annotation.get("occurrence", 0)))


def materialize_gold(record: dict[str, Any]) -> list[dict[str, Any]]:
    turns = validate_turns(record["turns"])
    output = []
    for event in record.get("events", []):
        predicate = resolve_annotation(turns, event["predicate"])
        if predicate is None or event.get("status") not in {"asserted", "possible", "not_asserted", "unknown"}:
            raise ValueError(f"{record.get('id')}: invalid predicate or status")
        arguments = []
        for argument in event.get("arguments", []):
            span = resolve_annotation(turns, argument)
            if span is None or span[0] > predicate[0] or argument.get("role") not in ROLES:
                raise ValueError(f"{record.get('id')}: invalid argument or future reference")
            arguments.append({"role": argument["role"], "span": span})
        output.append({"predicate": predicate, "status": event.get("status", "unknown"), "arguments": arguments})
    return output


def status_for_text(text: str, predicate_start: int, predicate_end: int, status_hint: str | None = None) -> str:
    if status_hint in {"asserted", "possible", "not_asserted", "unknown"}:
        return str(status_hint)
    sentence = re.split(r"[。！？!?；;]", text[:predicate_start])[-1]
    clause = re.split(r"[，,但却]", sentence)[-1]
    if is_quoted(text, predicate_start) or re.search(r"没有|没|不|未|别|是否", clause[-7:]):
        return "not_asserted"
    if (re.search(r"如果|假如|要是", sentence) or re.search(r"明天|可能|大概|希望|准备|会|愿意|猜|请|打算|要|说", clause)
            or text[predicate_start:predicate_end] in {"希望", "准备"}
            or re.match(r"[^。！；!?]*[？?]", text[predicate_end:])):
        return "possible"
    return "asserted"


def is_quoted(text: str, start: int) -> bool:
    prefix = text[:start]
    return prefix.rfind("“") > prefix.rfind("”") or prefix.count('"') % 2 == 1


def event_provenance(route: str, artifact: str) -> dict[str, str]:
    return provenance(route, commit="research-local", artifact=artifact, mode="shadow")


def build_result(turns: list[dict[str, str]], events: list[dict[str, Any]], candidates: list[dict[str, Any]], argument_candidates: list[dict[str, Any]], diagnostics: dict[str, Any], route: str, artifact: str, entities: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    turns = validate_turns(turns)
    prov = event_provenance(route, artifact)
    clean_events = []
    triples = []
    for index, event in enumerate(events):
        predicate = validate_span(event["predicate"], turns)
        event_status = event.get("status", "unknown")
        event_conf = confidence(event.get("confidence", 0.5), 0.5)
        arguments = []
        for argument in event.get("arguments", []):
            span = validate_span(argument["span"], turns)
            role = argument["role"]
            if role not in ROLES:
                continue
            arg = {"role": role, "span": span, "status": event_status, "confidence": confidence(argument.get("confidence", event_conf), event_conf), "provenance": dict(prov)}
            arguments.append(arg)
            triples.append({"predicate": predicate, "role": role, "span": span, "confidence": arg["confidence"], "provenance": dict(prov)})
        unresolved = event.get("unresolved", False)
        clean_events.append({
            "id": f"{route}:e{index}", "predicate": predicate, "lemma": span_to_text(turns, predicate),
            "kind": "open", "status": event_status, "confidence": event_conf,
            "source": event["source"], "factuality": event_status,
            "memory_eligible": event_status == "asserted" and not unresolved and event["source"] == "speaker",
            "unresolved": unresolved, "arguments": arguments, "provenance": dict(prov),
        })
    clean_candidates = []
    for candidate in candidates:
        span = validate_span(candidate["predicate"], turns)
        clean_candidates.append({"predicate": span, "evidence": list(candidate.get("evidence", [])), "status": "candidate", "confidence": confidence(candidate.get("confidence", 0.0)), "provenance": dict(prov)})
    clean_arguments = []
    for candidate in argument_candidates:
        clean_arguments.append({"predicate": validate_span(candidate["predicate"], turns), "role": candidate["role"], "span": validate_span(candidate["span"], turns), "status": "candidate", "confidence": confidence(candidate.get("confidence", 0.0)), "provenance": dict(prov), "evidence": candidate["evidence"]})
    clean_entities = []
    for entity in entities or []:
        clean_entities.append({"id": str(entity["id"]), "text": str(entity.get("text", "")), "kind": str(entity.get("kind", "thing")), "span": validate_span(entity["span"], turns), "status": "candidate", "confidence": confidence(entity.get("confidence", 0.5)), "provenance": dict(prov)})
    result = {"schema": SCHEMA, "events": clean_events, "candidates": clean_candidates, "argument_candidates": clean_arguments, "entities": clean_entities, "triples": triples, "diagnostics": diagnostics}
    return validate_result(result, turns)


def lexical_counts(records: Iterable[dict[str, Any]]) -> tuple[Counter[str], Counter[tuple[str, str]]]:
    predicates: Counter[str] = Counter()
    roles: Counter[tuple[str, str]] = Counter()
    for record in records:
        for event in record.get("events", []):
            predicate = str(event["predicate"].get("text", ""))
            predicates[predicate] += 1
            for argument in event.get("arguments", []):
                roles[(str(argument.get("text", "")), str(argument.get("role", "")))] += 1
    return predicates, roles
