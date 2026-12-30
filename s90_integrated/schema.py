"""Common S90 semantic contract.

All spans are ``[turn, utf16_start, utf16_end]`` in the unchanged input. The
contract keeps provenance, status and confidence on every semantic object so
shadow routes can be audited without concatenating their predictions.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

SCHEMA = "heart.semantic.v1"
STATUS = {"candidate", "asserted", "possible", "not_asserted", "unknown", "rejected"}
ROLES = {"actor", "theme", "experiencer", "time", "location", "instrument", "cause", "result", "recipient"}


class ContractError(ValueError):
    """Input or output violates the common semantic contract."""


def utf16_offsets(text: str) -> list[int]:
    offsets = [0]
    for char in text:
        offsets.append(offsets[-1] + (2 if ord(char) > 0xFFFF else 1))
    return offsets


def utf16_length(text: str) -> int:
    return utf16_offsets(text)[-1]


def validate_turns(turns: Any) -> list[dict[str, str]]:
    if not isinstance(turns, list) or not turns:
        raise ContractError("turns must be a non-empty list")
    clean: list[dict[str, str]] = []
    for index, item in enumerate(turns):
        if not isinstance(item, Mapping):
            raise ContractError(f"turn {index} must be an object")
        speaker, text = item.get("speaker"), item.get("text")
        if not isinstance(speaker, str) or not speaker.strip():
            raise ContractError(f"turn {index} speaker must be non-empty text")
        if not isinstance(text, str) or not text.strip():
            raise ContractError(f"turn {index} text must be non-empty text")
        try:
            text.encode("utf-16-le", "strict")
        except UnicodeEncodeError as exc:
            raise ContractError(f"turn {index} contains invalid Unicode") from exc
        clean.append({"speaker": speaker, "text": text})
    return clean


def validate_span(span: Any, turns: list[dict[str, str]], *, allow_empty: bool = False) -> list[int]:
    if not isinstance(span, (list, tuple)) or len(span) != 3:
        raise ContractError(f"span must be [turn,start,end], got {span!r}")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in span):
        raise ContractError(f"span coordinates must be integers, got {span!r}")
    turn, start, end = span
    if not 0 <= turn < len(turns):
        raise ContractError(f"span turn out of range: {span!r}")
    limit = utf16_length(turns[turn]["text"])
    if not 0 <= start <= end <= limit or (start == end and not allow_empty):
        raise ContractError(f"span outside UTF-16 bounds: {span!r} limit={limit}")
    valid_offsets = set(utf16_offsets(turns[turn]["text"]))
    if start not in valid_offsets or end not in valid_offsets:
        raise ContractError(f"span splits a UTF-16 surrogate pair: {span!r}")
    return [turn, start, end]


def span_key(span: Iterable[int]) -> tuple[int, int, int]:
    turn, start, end = span
    return int(turn), int(start), int(end)


def provenance(route: str, *, commit: str, artifact: str, mode: str = "primary") -> dict[str, str]:
    return {
        "route": str(route),
        "commit": str(commit),
        "artifact": str(artifact),
        "mode": str(mode),
    }


def status_for_event(event: Mapping[str, Any]) -> str:
    if event.get("unresolved"):
        return "unknown"
    factuality = event.get("factuality")
    if factuality in ("asserted", "possible", "not_asserted", "unknown"):
        return str(factuality)
    if event.get("memory_eligible"):
        return "asserted"
    return "possible"


def confidence(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        value = default
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        value = default
    return max(0.0, min(1.0, value))


def validate_result(result: Mapping[str, Any], turns: list[dict[str, str]]) -> dict[str, Any]:
    if result.get("schema") != SCHEMA:
        raise ContractError(f"schema must be {SCHEMA}")
    for key in ("events", "candidates", "entities", "triples", "argument_candidates", "diagnostics"):
        if key not in result:
            raise ContractError(f"missing result field {key}")
    seen: set[tuple[Any, ...]] = set()
    for event in result["events"]:
        if not isinstance(event, Mapping):
            raise ContractError("event must be an object")
        validate_span(event.get("predicate"), turns)
        if event.get("status") not in STATUS - {"candidate", "rejected"}:
            raise ContractError("event has invalid status")
        confidence(event.get("confidence"))
        for argument in event.get("arguments", []):
            role = argument.get("role")
            if role not in ROLES:
                raise ContractError(f"invalid role {role!r}")
            span = validate_span(argument.get("span"), turns)
            key = (span_key(event["predicate"]), role, span_key(span))
            if key in seen:
                raise ContractError(f"duplicate semantic output {key}")
            seen.add(key)
    for candidate in result["candidates"]:
        validate_span(candidate.get("predicate"), turns)
        if candidate.get("status") != "candidate":
            raise ContractError("candidate status must be candidate")
        confidence(candidate.get("confidence"))
    return dict(result)
