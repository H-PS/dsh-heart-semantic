"""Compile manually anchored annotations on stdin to a new JSONL dataset."""
from __future__ import annotations

import json
import re
import sys

from s90_integrated.schema import utf16_offsets

from .dataset import DATA, SPLITS, check_row, read_rows, stats

LABELS = dict(a="actor", b="theme", e="experiencer", t="time", l="location",
              i="instrument", c="cause", r="result", d="recipient", q="source")


def locate(texts, anchor, current=None):
    number, phrase, occurrence = re.fullmatch(r"(\d*)([^#]+)(?:#(\d+))?", anchor).groups()
    search = [int(number)] if number else range(len(texts))
    matches = [(turn, match.start()) for turn in search for match in re.finditer(re.escape(phrase), texts[turn])]
    if not number and any(turn == current for turn, start in matches):
        matches = [pair for pair in matches if pair[0] == current]
    if occurrence:
        matches = matches[int(occurrence) - 1:int(occurrence)]
    if len(matches) != 1:
        raise ValueError(f"non-unique anchor {anchor}: {matches}")
    turn, start = matches[0]
    offsets = utf16_offsets(texts[turn])
    return [turn, offsets[start], offsets[start + len(phrase)]], phrase


def annotate(texts, spec):
    flags, word, _, arguments = re.fullmatch(r'([-"^~?!=*]*)([^:]+)(:)?(.*)', spec).groups()
    predicate, phrase = locate(texts, word)
    fact = ("not_asserted" if any(mark in flags for mark in '-"^!*') else
            "unknown" if "?" in flags else "possible" if "~" in flags else "asserted")
    roles, words = {}, {}
    event = dict(predicate=predicate, predicate_text=phrase, roles=roles, role_text=words,
                 factuality=fact, negated="-" in flags, quoted='"' in flags,
                 hypothetical="^" in flags, implicit="=" in flags,
                 source="reported" if '"' in flags else "speaker")
    for argument in arguments.split(",") if arguments else []:
        label = LABELS[argument[0]]
        span, word = locate(texts, argument[1:], predicate[0])
        if label == "source":
            event.update(source_span=span, source_text=word)
        else:
            if label in roles:
                raise ValueError(f"duplicate {label}")
            roles[label], words[label] = span, word
    event["memory_eligible"] = fact == "asserted" and any(
        words.get(label) == "我" and roles[label][0] == predicate[0] for label in ("actor", "experiencer"))
    event["is_history_role"] = any(span[0] < predicate[0] for span in roles.values())
    return event


def compile_row(identifier, line):
    family, domain, dialogue, *events = line.split()
    texts = dialogue.split("|")
    turns = [dict(speaker="AB"[index % 2], text=text) for index, text in enumerate(texts)]
    gold = sorted((annotate(texts, spec) for spec in events), key=lambda event: event["predicate"])
    row = dict(id=identifier, family=family, domain=domain, turns=turns, gold=dict(events=gold))
    check_row(row)
    return row


def main(split):
    path = DATA / split / "rows.jsonl"
    if path.exists():
        raise FileExistsError(path)
    lines, errors = [], []
    for line in sys.stdin:
        if not line.strip():
            continue
        pattern, *variants = line.strip().split(";")
        if split == "HOLDOUT" and variants:
            raise ValueError("held-out scenes must be authored individually")
        for variant in variants or [""]:
            identifier = f"{split}-{len(lines) + 1:03d}"
            try:
                row = compile_row(identifier, pattern.format(*variant.split(",")))
            except Exception as exc:
                errors.append(f"{identifier}: {exc}")
                lines.append("")
                continue
            lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    if errors:
        raise ValueError("\n".join(errors))
    if len(lines) != SPLITS[split]:
        raise ValueError(f"unexpected count {len(lines)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        print(*lines, sep="\n", file=output)
    print(split, stats(read_rows(split)))


if __name__ == "__main__":
    main(sys.argv[1])
