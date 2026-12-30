"""Read original dialogues and resolve unambiguous surface labels to UTF-16."""
from pathlib import Path

from s90_integrated.schema import ROLES, utf16_offsets, validate_turns


def _span(turns, label):
    index, separator, fragment = label.partition(":")
    turn = int(index) if separator else len(turns) - 1
    surface, _, ordinal = (fragment if separator else label).partition("@")
    surface = surface.replace("_", " ")
    if not 0 <= turn < len(turns) or not surface:
        raise ValueError(f"invalid span label {label}")
    text = turns[turn]["text"]
    matches = [pos for pos in range(len(text)) if text.startswith(surface, pos)]
    occurrence = int(ordinal or 1)
    if not 1 <= occurrence <= len(matches) or (not ordinal and len(matches) != 1):
        raise ValueError(f"missing or ambiguous label {label}")
    start = matches[occurrence - 1]
    offsets = utf16_offsets(text)
    return [turn, offsets[start], offsets[start + len(surface)]]


def _event(turns, spec):
    predicate, flags, *arguments = spec.split()
    if flags not in {"A", "N", "Q", "H", "P", "U", "QN", "HN"}:
        raise ValueError(f"bad flags {flags}")
    status = {"A": "asserted", "U": "unknown", "P": "possible", "H": "possible"}
    event = {"predicate": _span(turns, predicate), "arguments": [],
             "negated": "N" in flags, "quoted": "Q" in flags, "hypothetical": "H" in flags,
             "factuality": status.get(flags, "not_asserted")}
    for argument in arguments:
        role, label = argument.split("=", 1)
        if role not in ROLES:
            raise ValueError(f"unknown role {role}")
        event["arguments"].append({"role": role, "span": _span(turns, label)})
    return event


def load(split):
    if split not in {"train", "dev", "cal", "challenge", "long"}:
        raise ValueError(split)
    rows = []
    path = Path(__file__).with_name("data") / f"{split}.tsv"
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        key, dialogue, *specs = line.split("\t")
        turns = validate_turns([{"speaker": ("A", "B")[index % 2], "text": text}
                                for index, text in enumerate(dialogue.split("|"))])
        try:
            events = [_event(turns, spec) for spec in specs]
        except ValueError as exc:
            raise ValueError(f"{split}:{number} {key}: {exc}") from exc
        rows.append({"id": key, "turns": turns, "gold": {"events": events}})
    return rows
