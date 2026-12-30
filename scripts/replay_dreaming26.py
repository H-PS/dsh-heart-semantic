"""Replay the offline Dreaming26 reality-separation contract."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
from time import perf_counter

from s90_integrated.schema import ContractError
from s90_lanes.dreaming import DreamSession


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "reports/s90-final/v3/DREAMING26.json"
EVENTS = [
    dict(id="e_walk", version=1, actor="owner", subject="公园", predicate="散步",
         at_utc=100, polarity="positive", factuality="asserted", state="active"),
    dict(id="e_cafe", version=1, actor="owner", subject="咖啡馆", predicate="喝咖啡",
         at_utc=200, polarity="positive", factuality="asserted", state="active"),
    dict(id="e_sea", version=1, actor="owner", subject="海边", predicate="看海",
         at_utc=300, polarity="positive", factuality="asserted", state="active"),
]


def _request(identifier, kind, sources, subject, at_utc, polarity="positive"):
    return dict(id=identifier, kind=kind, sources=sources, subject=subject,
                at_utc=at_utc, polarity=polarity)


REQUESTS = [
    _request("r1", "counterfactual", ["e_walk"], "公园", 100, "negated"),
    _request("r2", "alternate_subject", ["e_walk"], "咖啡馆", 100),
    _request("r3", "alternate_time", ["e_walk"], "公园", 200),
    _request("r4", "recombination", ["e_walk", "e_cafe"], "公园", 200),
    _request("r5", "reflection", ["e_walk"], "公园", 100),
    _request("r6", "association", ["e_walk", "e_cafe"], "公园", 200),
]


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * fraction))]


def _measure_only():
    session = DreamSession(scope="private", actor="owner")
    samples = []
    for _ in range(120):
        started = perf_counter()
        session.project(EVENTS, REQUESTS, now_utc=400)
        samples.append((perf_counter() - started) * 1000)
    print(json.dumps({
        "p50_ms": _percentile(samples, .50),
        "p95_ms": _percentile(samples, .95),
        "p99_ms": _percentile(samples, .99),
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }, sort_keys=True))


def _scenario():
    session = DreamSession(scope="private", actor="owner")
    original = deepcopy(EVENTS)
    packet = session.project(EVENTS, REQUESTS, now_utc=400)
    rebuilt = DreamSession(scope="private", actor="owner").project(EVENTS, REQUESTS, now_utc=400)
    invalid = [
        _request("bad-person", "alternate_subject", ["e_walk"], "陌生人", 100),
        _request("bad-time", "alternate_time", ["e_walk"], "公园", 999),
        _request("bad-polarity", "recombination", ["e_walk", "e_cafe"], "公园", 200, "negated"),
    ]
    rejected = 0
    for request in invalid:
        try:
            session.project(EVENTS, [request], now_utc=400)
        except ContractError:
            rejected += 1
    measurements = []
    for _ in range(3):
        result = subprocess.run(
            [sys.executable, "-m", "scripts.replay_dreaming26", "--measure-only"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        measurements.append(json.loads(result.stdout))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        capture_output=True, text=True,
    ).stdout.strip()
    candidates = packet["candidates"]
    return {
        "schema": "heart.dreaming26.evidence.v1",
        "source_commit": commit,
        "scope": "offline_read_only_projection",
        "reality": packet["reality"],
        "candidate_count": len(candidates),
        "candidate_kinds": sorted(item["kind"] for item in candidates),
        "all_hypothetical": all(item["factuality"] == "hypothetical" for item in candidates),
        "all_non_memory": all(not item["memory_eligible"] for item in candidates),
        "all_non_writing": all(not item["reality_write"] for item in candidates),
        "source_unchanged": EVENTS == original,
        "rebuild_equal": packet == rebuilt,
        "invalid_branch_rejections": rejected,
        "resource_runs": measurements,
        "resource_summary": {
            "p95_ms_max": max(item["p95_ms"] for item in measurements),
            "p99_ms_max": max(item["p99_ms"] for item in measurements),
            "rss_kib_max": max(item["rss_kib"] for item in measurements),
        },
        "assertions": {
            "reality_write_zero": packet["reality"]["write_count"] == 0,
            "six_bounded_candidates": len(candidates) == 6,
            "source_unchanged": EVENTS == original,
            "all_hypothetical": all(item["factuality"] == "hypothetical" for item in candidates),
            "all_non_memory": all(not item["memory_eligible"] for item in candidates),
            "all_non_writing": all(not item["reality_write"] for item in candidates),
            "rebuild_is_deterministic": packet == rebuilt,
            "invalid_branches_rejected": rejected == len(invalid),
        },
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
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
