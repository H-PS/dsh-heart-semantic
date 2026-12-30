"""Synthetic regression: seed-only edges must not starve real relation neighbours."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MEMORY_CORE = ROOT / "source" / "apps" / "memory-core"
sys.path.insert(0, str(MEMORY_CORE / "src"))
sys.path.insert(0, str(MEMORY_CORE / "tests"))

import test_retrieval as support  # noqa: E402

from memory_core.retrieval.channels import relation  # noqa: E402


def main() -> int:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    support.apply_amended_schema(
        conn, support.SchemaSource.open(MEMORY_CORE / "sql" / "authoritative" / "_v12_schema.sql")
    )
    try:
        for name in ("seed-a", "seed-b", "seed-c", "seed-d", "outside"):
            support.create(conn, f"plan-{name}", name, f"note {name}")
        edges = [
            ("seed-a", "seed-b", 1),
            ("seed-a", "seed-c", 2),
            ("seed-a", "seed-d", 3),
            ("seed-b", "seed-c", 4),
            ("seed-a", "outside", 5),
        ]
        for source, target, minute in edges:
            conn.execute(
                "INSERT INTO memory_relation (relation_id, tenant_id, bot_id, subject_id, "
                "source_memory_id, target_memory_id, relation_type, created_at) "
                "VALUES (?, 't1', 'b1', 's1', ?, ?, 'RELATED', ?)",
                (f"rel-{source}-{target}", source, target, f"2026-11-14T12:0{minute}:00Z"),
            )
        rows = relation(
            conn,
            ["seed-a", "seed-b", "seed-c", "seed-d"],
            limit=2,
            scope=("t1", "b1", "s1"),
        )
        print([(row.memory_id, row.rank) for row in rows])
        return 0 if [row.memory_id for row in rows] == ["outside"] else 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
