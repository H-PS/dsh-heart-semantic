"""Synthetic contract replay for the read-only Reflection projection."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
from math import ceil
from time import process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.reflection import ReflectionSession


BINDING = dict(stream="reflection", scope="thread", agent="voice", audience="owner")


def record(seq, action, **fields):
    return dict(BINDING, seq=seq, at_utc=seq, action=action, **fields)


def evidence(seq, kind, state, digest, **fields):
    return record(seq, "evidence", kind=kind, state=state, digest=digest, **fields)


def candidate(seq, name, error_type, subject, source, polarity="supports"):
    return record(seq, "candidate", candidate=name, error_type=error_type,
                  subject=subject, evidence=source, polarity=polarity)


def fixture():
    return [
        evidence(1, "receipt", "confirmed", "receipt-1"),
        candidate(2, "execution-1", "execution", "op-1", 1),
        evidence(3, "receipt", "unknown", "receipt-2"),
        candidate(4, "timing-1", "timing", "op-2", 3),
        evidence(5, "message", "missing", "message-1"),
        candidate(6, "listen-1", "listening", "message-1", 5),
        evidence(7, "feedback", "confirmed", "feedback-1"),
        candidate(8, "expression-1", "expression", "reply-1", 7, "contradicts"),
        evidence(9, "feedback", "confirmed", "feedback-2"),
        candidate(10, "expression-1", "expression", "reply-1", 9),
        evidence(11, "receipt", "confirmed", "receipt-1"),
        candidate(12, "execution-1", "execution", "op-1", 11),
    ]


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def dependencies(states):
    counts = dict(checked=0, retired=0, conflicts=0, support=0, reject=0,
                  missing=0, unknown=0)
    for chain in product(states, repeat=3):
        for polarity in ("supports", "contradicts"):
            rows = [evidence(1, "receipt", chain[0], "r"),
                    evidence(2, "effect", chain[1], "e", parent=1),
                    evidence(3, "display", chain[2], "d", parent=2),
                    candidate(4, "c", "execution", "op", 3, polarity)]
            session = ReflectionSession(**BINDING)
            packet = session.project(rows, through=4, now_utc=4)
            item, = packet["candidates"]
            expected = ("missing" if "missing" in chain else "unknown" if "unknown" in chain
                        else "supported" if polarity == "supports" else "rejected")
            assert item["status"] == expected
            counts["checked"] += 1
            counts[expected.removesuffix("ed")] += 1
            for source in (1, 2, 3):
                stream = rows + [record(5, "withdraw", source=source)]
                assert not ReflectionSession(**BINDING).project(
                    stream, through=5, now_utc=5)["candidates"]
                counts["retired"] += 1
            try:
                session.project(rows + [evidence(5, "display", chain[2], "d")],
                                through=5, now_utc=5)
            except ContractError:
                counts["conflicts"] += 1
            else:
                raise AssertionError("derived evidence lost its parent")
    return counts


def run(*, benchmark=False):
    rows = fixture()
    session = ReflectionSession(**BINDING)
    for through in range(1, len(rows) + 1):
        packet = session.project(rows[:through], through=through, now_utc=through)
        assert packet["through"] == through
    packet = ReflectionSession(**BINDING).project(rows, through=len(rows), now_utc=30)
    statuses = {item["candidate"]: item["status"] for item in packet["candidates"]}
    expected = {"execution-1": "supported", "expression-1": "disputed",
                "listen-1": "missing", "timing-1": "unknown"}
    assert statuses == expected, statuses
    assert list(next(item for item in packet["candidates"] if item["candidate"] == "execution-1")["evidence"]) == ["receipt-1"]
    assert "personality" not in packet and "experiences" not in packet

    withdrawn = rows + [record(13, "withdraw", source=1)]
    after_withdraw = ReflectionSession(**BINDING).project(withdrawn, through=13, now_utc=30)
    assert all(item["candidate"] != "execution-1" for item in after_withdraw["candidates"])

    rejected = 0
    for bad in (
        rows + [candidate(13, "execution-1", "execution", "op-1", 1)],
        [evidence(1, "receipt", "confirmed", "r1"), record(2, "withdraw", source=1),
         candidate(3, "bad", "execution", "op-1", 1)],
        [candidate(1, "bad", "execution", "op-1", 2)],
    ):
        try:
            ReflectionSession(**BINDING).project(bad, through=len(bad), now_utc=30)
        except ContractError:
            rejected += 1
        else:
            raise AssertionError("invalid reflection stream accepted")

    report = dict(schema="s90.reflection104.v1", host="NOT_RUN", blind="NOT_RUN",
                  external_calls=0, input_sha256=_digest(rows), rows=len(rows),
                  prefix_checks=len(rows), rejected_controls=rejected,
                  statuses=statuses,
                  withdrawn_candidate_count=len(packet["candidates"]) - len(after_withdraw["candidates"]))
    if benchmark:
        session = ReflectionSession(**BINDING)
        session.project(rows, through=len(rows), now_utc=30)
        samples = []
        for _ in range(100):
            start = process_time_ns()
            session.project(rows, through=len(rows), now_utc=30)
            samples.append((process_time_ns() - start) / 1e6)
        report["cost"] = dict(samples=len(samples), cpu_ms_p50_p95_p99=[
            round(sorted(samples)[ceil(p * len(samples)) - 1], 4) for p in (.5, .95, .99)])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--dependencies", action="store_true")
    args = parser.parse_args()
    report = run(benchmark=args.benchmark)
    if args.dependencies:
        report["dependencies"] = dependencies(("confirmed", "unknown", "missing"))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
