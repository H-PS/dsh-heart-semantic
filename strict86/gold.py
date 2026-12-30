"""Strict predicate-bound gold-frame binding for the S86 label-fix retrain."""
from __future__ import annotations

from collections import defaultdict
import re


def bind_turn_frames(triples, turn: int):
    """Bind same-turn actor/theme to each predicate without Cartesian pairing.

    Returns a set of complete frames ((pred),(actor),(theme)) for the requested
    turn, or None when any current-turn predicate is ambiguous, missing a
    role, or relies on a historical/other-turn role span (safe to skip).
    An empty set means the turn has no labelled predicate (no-event turn).
    """
    groups = defaultdict(lambda: {"actor": set(), "theme": set(), "invalid": False})
    has_current = False
    for item in triples:
        if isinstance(item, dict):
            pred = tuple(int(x) for x in item["predicate"])
            role = item["role"]
            span = tuple(int(x) for x in item["span"])
        else:
            pred, role, span = item
            pred = tuple(int(x) for x in pred)
            span = tuple(int(x) for x in span)
        if not pred or pred[0] != int(turn):
            continue
        has_current = True
        group = groups[pred]
        if role not in ("actor", "theme"):
            group["invalid"] = True
            continue
        if not span or span[0] != int(turn):
            # Historical or cross-turn role cannot form a current-turn frame.
            group["invalid"] = True
            continue
        group[role].add(span)
    if not has_current:
        return set()
    frames = set()
    for pred, group in groups.items():
        if group["invalid"] or len(group["actor"]) != 1 or len(group["theme"]) != 1:
            return None
        actor = next(iter(group["actor"]))
        theme = next(iter(group["theme"]))
        frames.add((pred, actor, theme))
    return frames


def assign_group_folds(group_ids, k: int = 5):
    """Deterministic dialogue-grouped fold assignment for every turn/row."""
    if k < 2:
        raise ValueError("k must be >= 2")
    unique = sorted(set(group_ids))
    mapping = {g: i % k for i, g in enumerate(unique)}
    return [mapping[g] for g in group_ids]


def annotated_line(line: str):
    """Local copy of the V73 inline-annotation parser (UTF-16 spans)."""
    grouped = defaultdict(dict)
    seq = defaultdict(int)
    turns = []
    for i, part in enumerate(line.split("|")):
        text = ""
        for match in re.finditer(r"\{([^{}]*)\}|<([^<>]*)>|\[([^\[\]]*)\]|([^{}<>\[\]]+)|.", part):
            if not match.lastindex:
                raise ValueError("unmatched delimiter")
            value = match.group(match.lastindex)
            if match.lastindex == 4:
                text += value
                continue
            role = ("actor", "predicate", "theme")[match.lastindex - 1]
            seq[role] += 1
            number = seq[role]
            if re.match(r"^[0-9]+:", value):
                number, value = value.split(":", 1)
                number = int(number)
            if not value or role in grouped[number]:
                raise ValueError("bad annotation")
            start = len(text.encode("utf-16-le")) // 2
            text += value
            grouped[number][role] = (i, start, len(text.encode("utf-16-le")) // 2)
        turns.append({"text": text, "speaker": "AB"[i % 2]})
    gold = set()
    for data in grouped.values():
        if len(data) != 3:
            raise ValueError("missing argument")
        pred = data["predicate"]
        for role in ("actor", "theme"):
            span = data[role]
            if span[0] > pred[0]:
                raise ValueError("bad binding")
            gold.add((pred, role, span))
    return turns, gold
