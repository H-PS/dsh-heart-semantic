"""Offline stress for relation() duplicate-edge ordering and SQL amplification.

Runs against the local authoritative schema with synthetic rows only. The
script prints measurements and exits non-zero when relation() executes more
than one SQL statement or retains OFFSET paging.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
import time
import tracemalloc
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MEMORY_CORE = ROOT / "source" / "apps" / "memory-core"
sys.path.insert(0, str(MEMORY_CORE / "src"))
sys.path.insert(0, str(MEMORY_CORE / "tests"))

import test_retrieval as support  # noqa: E402

from memory_core.retrieval.channels import (  # noqa: E402
    RELATION_CHANNEL_AGREEMENT,
    RELATION_GROUNDING,
    relation,
)
from memory_core.retrieval.graph_grounding import graph_reliability  # noqa: E402


class CountingConnection:
    """Delegate to a real connection while recording every relation query."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.queries: list[tuple[str, tuple[object, ...]]] = []

    def execute(self, sql: str, params: tuple[object, ...] = ()):
        self.queries.append((sql, tuple(params)))
        return self.conn.execute(sql, params)

    def __getattr__(self, name: str):
        return getattr(self.conn, name)

    def relation_metrics(self) -> dict[str, int]:
        offsets = []
        for sql, params in self.queries:
            if " OFFSET " in sql and params:
                offsets.append(int(params[-1]))
        return {
            "sql_count": len(self.queries),
            "offset_query_count": len(offsets),
            "max_offset": max(offsets, default=0),
            "sum_offsets": sum(offsets),
        }


def _minimal_relation_db(rows: list[tuple[str, str, str, str]]) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE memory_relation ("
        "source_memory_id TEXT NOT NULL, target_memory_id TEXT NOT NULL, "
        "relation_type TEXT NOT NULL, created_at TEXT NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO memory_relation "
        "(source_memory_id, target_memory_id, relation_type, created_at) "
        "VALUES (?, ?, ?, ?)",
        rows,
    )
    return conn


def _expected_reliability(support_count: int) -> str:
    reliability = graph_reliability(
        grounding=RELATION_GROUNDING,
        channel_agreement=RELATION_CHANNEL_AGREEMENT,
        support=support_count,
    )
    return f"one-hop relation (reliability {reliability:.2f})"


def _check_semantics() -> list[str]:
    failures: list[str] = []

    # Same created_at must keep SQLite rowid as the tie-breaker.
    conn = _minimal_relation_db(
        [
            ("seed", "z-first", "RELATED", "2026-01-01T00:00:00Z"),
            ("seed", "a-second", "RELATED", "2026-01-01T00:00:00Z"),
        ]
    )
    try:
        got = relation(conn, ["seed"], limit=2)
        if [(c.memory_id, c.rank) for c in got] != [("z-first", 1), ("a-second", 2)]:
            failures.append("rowid tie-break order changed")
    finally:
        conn.close()

    # The fetched final batch still contributes duplicate support after the cap
    # has been reached, matching the prior page semantics.
    conn = _minimal_relation_db(
        [
            ("seed", "a", "RELATED", "2026-01-01T00:00:00Z"),
            ("seed", "b", "RELATED", "2026-01-01T00:00:01Z"),
            ("seed", "a", "RELATED", "2026-01-01T00:00:02Z"),
            ("seed", "b", "RELATED", "2026-01-01T00:00:03Z"),
        ]
    )
    try:
        got = relation(conn, ["seed"], limit=2)
        reasons = [c.reason for c in got]
        expected_reason = _expected_reliability(2)
        if [c.memory_id for c in got] != ["a", "b"]:
            failures.append("final-batch support candidate order changed")
        if reasons != [expected_reason, expected_reason]:
            failures.append("final-batch duplicate support changed")
    finally:
        conn.close()

    return failures


def _reference_candidates(
    rows: list[tuple[str, str, str, str]], seeds: list[str], limit: int,
) -> list[tuple[str, int, float, str]]:
    seed_set = set(seeds)
    ordered = [
        (rowid, *row)
        for rowid, row in enumerate(rows)
        if (row[0] in seed_set or row[1] in seed_set)
        and not row[2].upper().startswith("CONFLICTS_WITH")
    ]
    ordered.sort(key=lambda item: (item[4], item[0]))
    batch_size = max(1, limit * 2)
    fetched: list[tuple[int, str, str, str, str]] = []
    seen: set[str] = set()
    for start in range(0, len(ordered), batch_size):
        page = ordered[start:start + batch_size]
        fetched.extend(page)
        for _, source, target, _, _ in page:
            neighbour = target if source in seed_set else source
            if neighbour not in seed_set:
                seen.add(neighbour)
        if len(seen) >= limit or len(page) < batch_size:
            break
    support: dict[str, int] = {}
    for _, source, target, _, _ in fetched:
        neighbour = target if source in seed_set else source
        if neighbour not in seed_set:
            support[neighbour] = support.get(neighbour, 0) + 1
    expected: list[tuple[str, int, float, str]] = []
    emitted: set[str] = set()
    for index, (_, source, target, _, _) in enumerate(fetched, start=1):
        neighbour = target if source in seed_set else source
        if neighbour in seed_set or neighbour in emitted:
            continue
        emitted.add(neighbour)
        expected.append(
            (
                neighbour,
                index,
                1.0 / index,
                _expected_reliability(support[neighbour]),
            )
        )
        if len(expected) == limit:
            break
    return expected


def _check_reference_differential() -> list[str]:
    rng = random.Random(84001)
    nodes = [f"node-{index}" for index in range(9)]
    failures: list[str] = []
    for case in range(120):
        seeds = rng.sample(nodes, rng.randint(1, 4))
        rows = []
        for _ in range(rng.randint(0, 80)):
            source = rng.choice(seeds) if rng.random() < 0.55 else rng.choice(nodes)
            target = rng.choice(nodes)
            if source == target:
                target = rng.choice([node for node in nodes if node != source])
            relation_type = rng.choice(
                [
                    "RELATED", "RELATED", "RELATED", "CONFLICTS_WITH",
                    "conflicts_with_extra", "SIMILAR",
                ]
            )
            created_at = f"2026-01-01T00:00:{rng.randint(0, 3):02d}Z"
            rows.append((source, target, relation_type, created_at))
        limit = rng.randint(1, 6)
        conn = _minimal_relation_db(rows)
        try:
            actual = [
                (c.memory_id, c.rank, c.score, c.reason)
                for c in relation(conn, seeds, limit=limit)
            ]
        finally:
            conn.close()
        expected = _reference_candidates(rows, seeds, limit)
        if actual != expected:
            failures.append(f"case {case}: {actual!r} != {expected!r}")
    return failures


def _measure_dense(
    duplicate_count: int, *, limit: int = 2, scoped: bool = False,
) -> dict[str, object]:
    if scoped:
        conn = sqlite3.connect(":memory:", isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        support.apply_amended_schema(
            conn,
            support.SchemaSource.open(
                MEMORY_CORE / "sql" / "authoritative" / "_v12_schema.sql"
            ),
        )
        for name in ("seed", "dup", "tail"):
            support.create(conn, f"plan-{name}", name, f"note {name}")
        for name in ("foreign-seed", "hidden"):
            support.create_scope(
                conn,
                f"plan-{name}",
                name,
                f"note {name}",
                tenant_id="t1",
                bot_id="b1",
                subject_id="s2",
            )
        relation_rows = [
            (
                f"dup-{index}",
                "t1",
                "b1",
                "s1",
                "seed",
                "dup",
                "RELATED",
                "2026-01-01T00:00:00Z",
            )
            for index in range(duplicate_count)
        ]
        relation_rows.append(
            (
                "tail-1",
                "t1",
                "b1",
                "s1",
                "seed",
                "tail",
                "RELATED",
                "2026-01-01T00:00:01Z",
            )
        )
        relation_rows.insert(
            0,
            (
                "foreign-first",
                "t1",
                "b1",
                "s2",
                "foreign-seed",
                "hidden",
                "RELATED",
                "2026-01-01T00:00:00Z",
            ),
        )
        conn.executemany(
            "INSERT INTO memory_relation "
            "(relation_id, tenant_id, bot_id, subject_id, source_memory_id, "
            "target_memory_id, relation_type, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            relation_rows,
        )
        seeds = ["seed", "foreign-seed"]
        scope = ("t1", "b1", "s1")
    else:
        rows = [
            ("seed", "dup", "RELATED", "2026-01-01T00:00:00Z")
            for _ in range(duplicate_count)
        ]
        rows.append(("seed", "tail", "RELATED", "2026-01-01T00:00:01Z"))
        conn = _minimal_relation_db(rows)
        seeds = ["seed"]
        scope = None

    try:
        wrapper = CountingConnection(conn)
        started = time.perf_counter()
        candidates = relation(wrapper, seeds, limit=limit, scope=scope)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        metrics = wrapper.relation_metrics()
        got = [(c.memory_id, c.rank) for c in candidates]
        expected = [("dup", 1), ("tail", duplicate_count + 1)]
        semantics_ok = got == expected and len(candidates) == 2
        support_ok = (
            len(candidates) == 2
            and candidates[0].reason == _expected_reliability(duplicate_count)
            and candidates[1].reason == _expected_reliability(1)
        )
        return {
            "duplicate_count": duplicate_count,
            "scoped": scoped,
            "limit": limit,
            "elapsed_ms": round(elapsed_ms, 3),
            **metrics,
            "semantics_ok": semantics_ok and support_ok,
            "got": got,
        }
    finally:
        conn.close()


def _peak_bytes(duplicate_count: int) -> int:
    rows = [
        ("seed", "dup", "RELATED", "2026-01-01T00:00:00Z")
        for _ in range(duplicate_count)
    ]
    rows.append(("seed", "tail", "RELATED", "2026-01-01T00:00:01Z"))
    conn = _minimal_relation_db(rows)
    try:
        wrapper = CountingConnection(conn)
        tracemalloc.start()
        try:
            relation(wrapper, ["seed"], limit=2)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        return peak
    finally:
        conn.close()


def main() -> int:
    semantic_failures = _check_semantics()
    reference_failures = _check_reference_differential()
    unscoped_sizes = (500, 1000, 2000, 4000)
    scoped_sizes = (250, 500, 1000)
    unscoped = [
        _measure_dense(size, scoped=False) for size in unscoped_sizes
    ]
    scoped = [
        _measure_dense(size, scoped=True) for size in scoped_sizes
    ]
    peak_4000 = _peak_bytes(4000)
    performance_failures = [
        item
        for item in (*unscoped, *scoped)
        if item["sql_count"] != 1 or item["offset_query_count"] != 0
    ]
    payload = {
        "semantic_failures": semantic_failures,
        "reference_cases": 120,
        "reference_failure_count": len(reference_failures),
        "unscoped": unscoped,
        "scoped": scoped,
        "peak_bytes_at_4000": peak_4000,
        "performance_failures": len(performance_failures),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 1 if semantic_failures or reference_failures or performance_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
