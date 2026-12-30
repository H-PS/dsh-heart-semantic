"""Public query API for the audit36 capability matrix."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .audit import DEFAULT_REPORT, TASKS


def summary() -> dict[str, Any]:
    """Return status counts and a compact list of outstanding gaps.

    The checked-in audit report is preferred when present.  Falling back to the
    deterministic task manifest keeps this function usable before the first
    audit run and avoids running tests during an import by an integrator.
    """
    tasks = [dict(task) for task in TASKS]
    if DEFAULT_REPORT.is_file():
        try:
            report = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
            if report.get("schema") == "s90.audit36.v1" and isinstance(report.get("tasks"), list):
                tasks = [item for item in report["tasks"] if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            pass
    counts: dict[str, int] = {status: 0 for status in ("PASS", "PARTIAL", "GAP", "NOT_RUN")}
    gaps: list[dict[str, Any]] = []
    for task in tasks:
        status = str(task.get("status", "NOT_RUN"))
        counts[status] = counts.get(status, 0) + 1
        if status in {"PARTIAL", "GAP", "NOT_RUN"}:
            gaps.append({"id": task.get("id"), "name": task.get("name"), "status": status, "gap": task.get("gap", "")})
    return {"schema": "s90.audit36.summary.v1", "total": len(tasks), "status_counts": counts, "gaps": gaps}
