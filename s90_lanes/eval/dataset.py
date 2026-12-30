"""Read and audit the four annotated splits; never repair data on read."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from s90_integrated.schema import ROLES, validate_span, validate_turns

DATA = Path(__file__).with_name("data")
SPLITS = {"train": 200, "dev": 80, "CAL": 50, "HOLDOUT": 120}
DOMAINS = {"daily", "task", "qa", "recall"}
FLAGS = ("negated", "quoted", "hypothetical")
HOLDOUT_SHA256 = "1e8bc5e0e9e43bb6d8112e3fedabedc8186314958fc98d3b16dc44521b52f296"


def surface(turns, span):
    turn, start, end = validate_span(span, turns)
    return turns[turn]["text"].encode("utf-16-le")[2 * start:2 * end].decode("utf-16-le")


def check_row(row):
    turns = validate_turns(row["turns"])
    if len(turns) < 2 or not row["family"] or not row["id"] or row["domain"] not in DOMAINS:
        raise ValueError("invalid dialogue metadata")
    seen = set()
    for event in row["gold"]["events"]:
        predicate = event["predicate"]
        if surface(turns, predicate) != event["predicate_text"] or tuple(predicate) in seen:
            raise ValueError("predicate mismatch or duplicate")
        seen.add(tuple(predicate))
        roles = event["roles"]
        if roles.keys() != event["role_text"].keys() or not roles.keys() <= ROLES:
            raise ValueError("invalid role labels")
        for role, span in roles.items():
            if surface(turns, span) != event["role_text"][role] or span[0] > predicate[0]:
                raise ValueError("incorrect or future argument")
        if event["is_history_role"] is not any(span[0] < predicate[0] for span in roles.values()):
            raise ValueError("history mismatch")
        if event["factuality"] not in {"asserted", "possible", "not_asserted", "unknown"}:
            raise ValueError("invalid factuality")
        if not all(type(event[field]) is bool for field in (*FLAGS, "memory_eligible", "implicit")):
            raise ValueError("invalid event flags")
        if event["memory_eligible"] and event["factuality"] != "asserted":
            raise ValueError("non-asserted memory")
        if event["source"] != ("reported" if event["quoted"] else "speaker"):
            raise ValueError("inconsistent source")
        if "source_span" in event and surface(turns, event["source_span"]) != event["source_text"]:
            raise ValueError("source mismatch")


def split_name(value):
    for split in SPLITS:
        if value.lower() == split.lower():
            return split
    raise ValueError(f"unknown split {value}")


def verify_holdout(root=DATA):
    folder = root / "HOLDOUT"
    path = folder / "rows.jsonl"
    if folder.is_symlink() or set(folder.iterdir()) != {path} or path.is_symlink() or not path.is_file():
        raise ValueError("unexpected HOLDOUT file set")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HOLDOUT_SHA256:
        raise ValueError("frozen HOLDOUT SHA256 mismatch")
    for manifest in ("SHA256SUMS.txt", "HOLDOUT-SHA256.txt"):
        expected = f"{HOLDOUT_SHA256}  HOLDOUT/rows.jsonl\n".encode()
        if (root / manifest).read_bytes() != expected:
            raise ValueError(f"changed manifest: {manifest}")
    return raw


def read_rows(split, root=DATA):
    name = split_name(split)
    raw = verify_holdout(root) if name == "HOLDOUT" else (root / name / "rows.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != SPLITS[name] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{name}: invalid sample count or duplicate IDs")
    for row in rows:
        try:
            check_row(row)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'{row["id"]}: {exc}') from exc
    return rows


def stats(rows):
    counts = Counter(samples=len(rows), families=len({row["family"] for row in rows}))
    for row in rows:
        events = row["gold"]["events"]
        counts.update(turns=len(row["turns"]), events=len(events), empty=not events,
                      long=len(row["turns"]) >= 20)
        for event in events:
            spans = event["roles"].values()
            counts.update(roles=len(spans), history=sum(span[0] < event["predicate"][0] for span in spans))
            counts.update(flag for flag in (*FLAGS, "implicit", "memory_eligible") if event[flag])
    return dict(counts)


def fingerprints(row):
    texts = [turn["text"] for turn in row["turns"]]
    yield "dialogue", re.sub(r"\W", "", "|".join(texts)).casefold()
    masked = [bytearray(text, "utf-16-le") for text in texts]
    for event in row["gold"]["events"]:
        for turn, start, end in [event["predicate"], *event["roles"].values()]:
            masked[turn][2 * start:2 * end] = b"#\0" * (end - start)
    skeleton = "|".join(text.decode("utf-16-le") for text in masked)
    yield "frame", re.sub("#+", "#", skeleton)


def audit(root=DATA):
    owners = {}
    results = {}
    for split in SPLITS:
        rows = read_rows(split, root)
        for row in rows:
            for key in [("id", row["id"]), ("family", row["family"]), *fingerprints(row)]:
                previous = owners.setdefault(key, (split, row["id"]))
                if previous[0] != split or (previous[1] != row["id"] and (split == "HOLDOUT" or key[0] == "dialogue")):
                    raise ValueError(f"{key[0]} overlap: {previous[1]} and {row['id']}")
        results[split] = stats(rows)
    return results


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
