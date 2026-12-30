"""Replay the offline Proactive21 queue contract and write verified local evidence."""
from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
from time import perf_counter
from statistics import mean

from s90_lanes.proactive import LocalAgenda, Principal, provision


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/s90-final/v3/PROACTIVE21.json"
OWNER = Principal("fixture", "private")


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def _counts(path):
    with closing(sqlite3.connect(path)) as db:
        return {
            "jobs": db.execute("SELECT count(*) FROM jobs").fetchone()[0],
            "pending": db.execute("SELECT count(*) FROM jobs WHERE state='pending'").fetchone()[0],
            "inbox": db.execute("SELECT count(*) FROM inbox").fetchone()[0],
            "stopped": db.execute("SELECT count(*) FROM stopped").fetchone()[0],
        }


def _measure_only():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "measure.sqlite"
        generation = provision(path, OWNER)
        now = [10]
        agenda = LocalAgenda(path, generation, clock=lambda: now[0])
        agenda.approve(OWNER, "measure", body="本地校准", triggers=(12,), expires_utc=20)
        samples = []
        for _ in range(120):
            started = perf_counter()
            agenda.pending(OWNER)
            samples.append((perf_counter() - started) * 1000)
        print(json.dumps({
            "p50_ms": _percentile(samples, .50),
            "p95_ms": _percentile(samples, .95),
            "p99_ms": _percentile(samples, .99),
            "mean_ms": mean(samples),
            "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }, sort_keys=True))


def _crash_child(path, generation):
    child = textwrap.dedent(
        """
        import os
        import sys
        from s90_lanes.proactive import LocalAgenda, Principal

        path, generation = sys.argv[1:]
        owner = Principal("fixture", "private")
        agenda = LocalAgenda(path, generation, clock=lambda: 12)

        def crash(_db, _task):
            os._exit(23)

        agenda._receipt = crash
        agenda.tick(owner)
        raise SystemExit(99)
        """
    )
    return subprocess.run(
        [sys.executable, "-c", child, str(path), generation],
        cwd=ROOT,
        check=False,
    )


def _scenario():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        merge_path = root / "merge.sqlite"
        merge_generation = provision(merge_path, OWNER)
        merge_now = [10]
        merge_agenda = LocalAgenda(merge_path, merge_generation, clock=lambda: merge_now[0])
        merge_agenda.approve(OWNER, "merge", body="合并触发", triggers=(12, 15, 15, 17), expires_utc=20)
        merge_now[0] = 16
        merge_receipt, = merge_agenda.tick(OWNER)

        path = root / "queue.sqlite"
        generation = provision(path, OWNER)
        now = [10]
        agenda = LocalAgenda(path, generation, clock=lambda: now[0])
        agenda.approve(OWNER, "a_merge", body="合并触发", triggers=(12, 15, 15, 17), expires_utc=20)
        agenda.approve(OWNER, "b_gated", body="条件提醒", triggers=(12, 16),
                       expires_utc=20, condition_id="available")
        agenda.approve(OWNER, "c_plain", body="普通提醒", triggers=(12, 18), expires_utc=20)

        now[0] = 12
        first = agenda.tick(OWNER, satisfied=("other",), limit=1)
        queue_after_limit = agenda.pending(OWNER)
        restarted = LocalAgenda(path, generation, clock=lambda: now[0])
        queue_after_restart = restarted.pending(OWNER)
        second = restarted.tick(OWNER, satisfied=("other",))
        queue_after_condition_gate = restarted.pending(OWNER)
        now[0] = 13
        no_early_gate = restarted.tick(OWNER, satisfied=("other",))
        now[0] = 16
        gated = restarted.tick(OWNER, satisfied=("available",))
        queue_final = restarted.pending(OWNER)
        terminal_path = root / "terminal.sqlite"
        terminal_generation = provision(terminal_path, OWNER)
        terminal_now = [10]
        terminal = LocalAgenda(terminal_path, terminal_generation, clock=lambda: terminal_now[0])
        terminal.approve(OWNER, "stop_me", body="停止测试", triggers=(12,), expires_utc=20)
        stopped = terminal.stop(OWNER, "stop_me", reason="completed")
        terminal_now[0] = 12
        terminal_tick = terminal.tick(OWNER)

        crash_path = root / "crash.sqlite"
        crash_generation = provision(crash_path, OWNER)
        crash_agenda = LocalAgenda(crash_path, crash_generation, clock=lambda: 10)
        crash_agenda.approve(OWNER, "crash_me", body="中断测试", triggers=(12,), expires_utc=20)
        crash_result = _crash_child(crash_path, crash_generation)
        recovered = LocalAgenda(crash_path, crash_generation, clock=lambda: 12)
        crash_queue_after_restart = recovered.pending(OWNER)
        crash_inbox_after_restart = _counts(crash_path)["inbox"]
        crash_delivery = recovered.tick(OWNER)

        measurements = []
        for _ in range(3):
            measured = subprocess.run(
                [sys.executable, "-m", "scripts.replay_proactive21", "--measure-only"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            measurements.append(json.loads(measured.stdout))

        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        return {
            "schema": "heart.proactive21.evidence.v1",
            "source_commit": commit,
            "scope": "offline_local_sqlite",
            "operator": "fixture",
            "owner_scope": "private",
            "merged_delivery": {
                "task": merge_receipt.task,
                "coalesced": merge_receipt.coalesced,
                "inbox_rows": _counts(merge_path)["inbox"],
            },
            "queue": {
                "first_delivery": [item.task for item in first],
                "after_limit": list(queue_after_limit),
                "after_restart": list(queue_after_restart),
                "restart_equal": queue_after_limit == queue_after_restart,
                "second_delivery": [item.task for item in second],
                "after_condition_gate": list(queue_after_condition_gate),
                "blocked_early_delivery": [item.task for item in no_early_gate],
                "gated_delivery": [item.task for item in gated],
                "final_pending": list(queue_final),
                "inbox_rows": _counts(path)["inbox"],
            },
            "terminal_stop": {
                "state": stopped.state,
                "settled_utc": stopped.settled_utc,
                "tick_after_stop": [item.task for item in terminal_tick],
                "counts": _counts(terminal_path),
            },
            "process_interruption": {
                "child_exit": crash_result.returncode,
                "pending_after_restart": list(crash_queue_after_restart),
                "inbox_after_restart": crash_inbox_after_restart,
                "delivery_after_restart": [item.task for item in crash_delivery],
                "counts_after_recovery": _counts(crash_path),
            },
            "resource_runs": measurements,
            "resource_summary": {
                "p95_ms_max": max(item["p95_ms"] for item in measurements),
                "p99_ms_max": max(item["p99_ms"] for item in measurements),
                "rss_kib_max": max(item["rss_kib"] for item in measurements),
            },
            "assertions": {
                "merged_once": merge_receipt.coalesced == 2 and _counts(merge_path)["inbox"] == 1,
                "queue_survives_restart": queue_after_limit == queue_after_restart,
                "condition_blocks_until_satisfied": not no_early_gate and [item.task for item in gated] == ["b_gated"],
                "terminal_stop_clears_delivery": stopped.state == "completed" and not terminal_tick,
                "crash_rolls_back_effect": crash_result.returncode == 23 and crash_queue_after_restart == ("crash_me",)
                and crash_inbox_after_restart == 0 and [item.task for item in crash_delivery] == ["crash_me"],
            },
        }


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if argv == ["--measure-only"]:
        _measure_only()
        return 0
    output = Path(argv[1]) if len(argv) == 2 and argv[0] == "--output" else DEFAULT_OUTPUT
    payload = json.dumps(_scenario(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if not payload.strip():
        raise RuntimeError("empty evidence")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(payload, encoding="utf-8")
    os.replace(temporary, output)
    print(json.dumps({"output": str(output), "bytes": output.stat().st_size}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
