"""Re-runnable audit for the S90 R7 36-item capability list.

The audit deliberately limits execution to Python unit tests in the sanitized
worktree.  It never imports or walks ``source/`` and never executes anything
under ``checks/``.  Test stdout is retained in the JSON report so a later lane
can distinguish a real pass from a missing research artifact.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
LANE_DIR = Path(__file__).resolve().parent
DEFAULT_REPORT = LANE_DIR / "audit-report.json"

# These are the only test modules the audit executes.  They are all in the
# sanitized tree and none touches the forbidden source/checks paths.
TEST_MODULES = (
    "joint88.test_joint88",
    "joint89.test_joint89",
    "pred89.test_pred89",
    "strict86.test_strict86",
    "s90_integrated.test_contract",
    "semantic.test_encoder",
    "baselines.s89_b.test_s89",
)


def _task(
    number: int,
    name: str,
    status: str,
    evidence: str,
    dependencies: list[int],
    phase: str,
    route: str,
    gap: str,
) -> dict[str, Any]:
    return {
        "id": number,
        "name": name,
        "status": status,
        "evidence": evidence,
        "dependencies": dependencies,
        "phase": phase,
        "algorithm_route": route,
        "gap": gap,
    }


# Evidence is restricted to this worktree's own algorithm and contract files.
# Capabilities whose production adapters were isolated are intentionally
# NOT_RUN even when the historical matrix mentioned a source path.
TASKS: tuple[dict[str, Any], ...] = (
    _task(1, "统一接入/打断", "NOT_RUN", "S90-MERGE-REPORT.md:60; no sanitized adapter test", [], "阶段4", "envelope state machine with cancel/idempotency", "TG/QQ/DSH host and pre-send cancellation are unavailable"),
    _task(2, "Identity", "NOT_RUN", "S90-MERGE-REPORT.md:60; no cross-channel test", [1], "阶段2", "scoped entity registry with alias and binding histories", "cross-channel alias/identity evidence is absent"),
    _task(3, "Envelope", "NOT_RUN", "S90-MERGE-REPORT.md:60; no media/retraction test", [1], "阶段4", "immutable message envelope with revision chain", "media, quote, source-id and retraction host tests are absent"),
    _task(4, "Semantic", "PARTIAL", "s90_integrated/test_contract.py:21-49 (3 PASS); reports/s90-stage0-four-arm.json:35-44", [], "阶段1", "candidate proposal plus constrained joint decoding", "only 3 synthetic rows, external B is the primary route, formal 120x3/40 and natural-dialogue targets are NOT_RUN"),
    _task(5, "CSM", "NOT_RUN", "S90-MERGE-REPORT.md:60; no sanitized CSM entry point", [4, 9], "阶段2", "single-pass context workspace with typed event links", "real/fiction and temporal workspace behavior is unverified"),
    _task(6, "Attention", "NOT_RUN", "S90-MERGE-REPORT.md:60; no focus transition test", [4, 7], "阶段2", "versioned focus state with stale-update rejection", "topic switch, cancel, correction and expiry are untested"),
    _task(7, "PCO", "NOT_RUN", "S90-MERGE-REPORT.md:60; no context-orchestrator test", [4, 6, 9], "阶段2", "causal turn window plus identity-scoped long-term intent", "correction and alias isolation are unverified"),
    _task(8, "CMS", "NOT_RUN", "S90-MERGE-REPORT.md:60; no compression test", [7, 9], "阶段3", "reversible evidence-preserving compression", "compression threshold, restore, revoke and token-cost evidence are absent"),
    _task(9, "Memory Core", "NOT_RUN", "S90-MERGE-REPORT.md:60; no Core runtime test", [3, 4], "阶段2", "evidence-bound lexical/vector retrieval with versioned writes", "Core implementation is isolated and formal read/write evidence is absent"),
    _task(10, "Association", "NOT_RUN", "S90-MERGE-REPORT.md:60; no association benchmark", [4, 9], "阶段2", "budgeted graph expansion with refusal threshold", "three-way recall/association comparison is absent"),
    _task(11, "Emotion", "NOT_RUN", "S90-MERGE-REPORT.md:60; no emotion behavior test", [4, 9], "阶段2", "local frame evidence with target/source attribution", "emotion object, irony, quotation and mixed-state evidence are absent"),
    _task(12, "Affect/Mood", "NOT_RUN", "S90-MERGE-REPORT.md:60; no mood state test", [11, 15], "阶段2", "single-source mood timeline with repetition suppression", "evolution and natural-response effects are unverified"),
    _task(13, "Relationship", "NOT_RUN", "S90-MERGE-REPORT.md:60; no relationship evidence test", [2, 9], "阶段2", "scoped evidence-backed relation records", "stable versus temporary relation behavior is unverified"),
    _task(14, "Personality", "NOT_RUN", "S90-MERGE-REPORT.md:60; no personality blind test", [13, 17], "阶段3", "stable traits separated from per-turn style controls", "long-term stability and blind response evidence are absent"),
    _task(15, "Life/Livingness", "NOT_RUN", "S90-MERGE-REPORT.md:60; no life-state test", [9], "阶段2", "timezone-aware plan/activity ledger with legal provenance", "plan versus completed experience and timezone behavior are unverified"),
    _task(16, "Self Model", "NOT_RUN", "S90-MERGE-REPORT.md:60; no capability-state test", [9, 20], "阶段3", "permission and capability ledger with failure states", "permission, failure and expiry evidence are absent"),
    _task(17, "PAS", "NOT_RUN", "S90-MERGE-REPORT.md:60; no assembly/token test", [5, 6, 7, 9, 11, 12, 13, 14, 15, 16], "阶段2", "budgeted read-only material assembly with provenance", "actual model request and token comparison are absent"),
    _task(18, "Gateway", "NOT_RUN", "S90-MERGE-REPORT.md:60; no provider-host test", [16, 20], "阶段4", "provider adapter with observable budget/cancel receipts", "real provider and billing observation are unavailable"),
    _task(19, "行为选择", "NOT_RUN", "S90-MERGE-REPORT.md:60; no behavior-policy test", [4, 16, 20], "阶段2", "typed intent classifier with preview/execute boundary", "natural behavior-choice blind test is absent"),
    _task(20, "Tool Runtime", "NOT_RUN", "S90-MERGE-REPORT.md:60; no tool-runtime test", [16, 18], "阶段4", "scoped tool call ledger with confirmation and unknown receipt", "real tool authorization and idempotency are unverified"),
    _task(21, "Proactive", "NOT_RUN", "S90-MERGE-REPORT.md:60; no proactive scheduler test", [6, 15, 20], "阶段3", "condition-triggered task queue with completion stop", "reminder, dedupe and real-result evidence are absent"),
    _task(22, "Experience", "NOT_RUN", "S90-MERGE-REPORT.md:60; no experience-log test", [16, 20], "阶段3", "participation/source-separated experience ledger", "generated, submitted and delivered states are unverified"),
    _task(23, "Feedback", "NOT_RUN", "S90-MERGE-REPORT.md:60; no feedback-binding test", [22, 24], "阶段3", "message-segment feedback links with local correction", "object binding and revoke behavior are absent"),
    _task(24, "Evidence", "NOT_RUN", "S90-MERGE-REPORT.md:60; no proposition evidence test", [3, 9, 22], "阶段3", "proposition-level provenance and retraction propagation", "independent versus quoted evidence is unverified"),
    _task(25, "Reflection", "NOT_RUN", "S90-MERGE-REPORT.md:60; no reflection test", [22, 23, 24], "阶段3", "error-type classifier tied to receipts and evidence", "error distinctions and no-personality-write guard are absent"),
    _task(26, "Dreaming", "NOT_RUN", "S90-MERGE-REPORT.md:60; no background-reflection test", [9, 24, 25], "阶段3", "offline candidate generation in a reality-separated store", "counterfactual and dream/reality separation are unverified"),
    _task(27, "Personality Evolution", "NOT_RUN", "S90-MERGE-REPORT.md:60; no evolution review test", [14, 23, 24, 25], "阶段3", "reviewed cross-context trait proposals with publish/rollback", "longitudinal review and rollback are absent"),
    _task(28, "Semantic Learning", "GAP", "semantic/encoder.py:24-54; semantic/test_encoder.py:20-60 (blocked by missing spans dependency)", [4], "阶段1", "frozen family holdout with counterexamples and leakage checks", "no independent frozen semantic gain evidence in this worktree"),
    _task(29, "Replay/Rollback", "NOT_RUN", "S90-MERGE-REPORT.md:60; checks/ is intentionally not executed", [8, 9, 12, 16], "阶段3", "versioned deterministic replay with revoke propagation", "cross-module replay and no-resend evidence are unavailable"),
    _task(30, "治理", "NOT_RUN", "S90-MERGE-REPORT.md:60; no governance runtime test", [16, 18, 20], "阶段3", "capability registry with grey-release and audit log", "observable disable/revoke and safe downgrade are unverified"),
    _task(31, "Capability Manager", "NOT_RUN", "S90-MERGE-REPORT.md:60; no capability discovery test", [18, 20, 30], "阶段4", "provider-isolated capability registry and version resolver", "plugin unload and unauthorized-command checks are absent"),
    _task(32, "Device Manager", "NOT_RUN", "S90-MERGE-REPORT.md:60; device adapters isolated", [20, 30], "阶段6", "simulated device contract with emergency stop and handoff", "only local authorized simulation can provide evidence"),
    _task(33, "Perception", "NOT_RUN", "S90-MERGE-REPORT.md:60; device adapters isolated", [32], "阶段6", "approved-window perception with minimal diffs and retention", "no approved device/window simulation evidence is present"),
    _task(34, "Action Planner", "NOT_RUN", "S90-MERGE-REPORT.md:60; device adapters isolated", [19, 20, 32], "阶段6", "preview-first plan graph with invalidated confirmations", "plan mutation and stale-confirmation simulation are absent"),
    _task(35, "Execution Verifier", "NOT_RUN", "S90-MERGE-REPORT.md:60; device adapters isolated", [20, 22, 34], "阶段6", "receipt verifier with partial/unknown and invariant checks", "real or simulated receipt matrix is unavailable"),
    _task(36, "Skill Learning", "NOT_RUN", "S90-MERGE-REPORT.md:60; device adapters isolated", [31, 32, 34, 35], "阶段6", "versioned redacted workflow templates with reauthorization", "device contract and permission reauthorization are unverified"),
)


def _run_test(module: str) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    command = [sys.executable, "-m", "unittest", "-v", module]
    proc = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    output = proc.stdout
    ran_match = re.search(r"Ran (\d+) tests?", output)
    failure_match = re.search(r"FAILED \(([^)]*)\)", output)
    if proc.returncode == 0:
        status = "PASS"
    elif "FileNotFoundError" in output or "ModuleNotFoundError" in output or "ImportError" in output:
        status = "BLOCKED"
    else:
        status = "FAIL"
    return {
        "module": module,
        "command": " ".join(command),
        "exit_code": proc.returncode,
        "status": status,
        "tests_run": int(ran_match.group(1)) if ran_match else 0,
        "failure_summary": failure_match.group(1) if failure_match else ("OK" if proc.returncode == 0 else "unparsed"),
        "output": output,
    }


def _static_inventory() -> dict[str, Any]:
    allowed = ("joint88", "joint89", "pred89", "strict86", "s90_integrated", "baselines/s89_b")
    files: list[str] = []
    for relative in allowed:
        directory = ROOT / relative
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*.py")):
            files.append(path.relative_to(ROOT).as_posix())
    # This is an assertion about the audit's traversal, not a scan of forbidden
    # content.  Keeping the names here makes the safety boundary machine-checkable.
    return {
        "allowed_roots": list(allowed),
        "python_files": files,
        "forbidden_roots_not_traversed": ["source", "checks"],
    }


def _failure_attribution() -> dict[str, Any]:
    # Counts are from the checked-in stage-0 report and its 3-row fixture.  The
    # denominator is stated so these are not presented as formal holdout scores.
    return {
        "basis": "reports/s90-stage0-four-arm.json:35-44 and s90_integrated/score.py:41-103",
        "scope": "S90-integrated stage-0 synthetic fixture, 3 rows, 12 gold roles",
        "items": [
            {"cause": "谓词漏检", "count": 0, "denominator": 6, "share": 0.0},
            {"cause": "论元池外", "count": 2, "denominator": 12, "share": 0.166667},
            {"cause": "跨轮回指错误", "count": 2, "denominator": 5, "share": 0.4},
            {"cause": "事实性误判", "count": 0, "denominator": 6, "share": 0.0},
        ],
        "note": "失败类型可重叠，百分比各自使用该类型分母，不是加总占比。",
    }


def _git_metadata() -> dict[str, Any]:
    """Capture the version that was actually audited without reading history files."""
    def run(*args: str) -> list[str]:
        proc = subprocess.run(
            ["git", *args], cwd=ROOT, text=True, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, check=False,
        )
        if proc.returncode:
            return []
        return [line for line in proc.stdout.splitlines() if line.strip()]

    head = run("rev-parse", "--short", "HEAD")
    return {
        "head": head[0] if head else "UNKNOWN",
        "recent_commits": run("log", "--oneline", "-5"),
        "tags": run("tag", "--list", "--sort=version:refname"),
    }


def build_report(*, run_tests: bool = True) -> dict[str, Any]:
    tests = [_run_test(module) for module in TEST_MODULES] if run_tests else []
    return {
        "schema": "s90.audit36.v1",
        "root": str(ROOT),
        "tests": tests,
        "inventory": _static_inventory(),
        "tasks": [dict(task) for task in TASKS],
        "failure_attribution": _failure_attribution(),
        "versions": _git_metadata(),
    }


def write_report(path: Path = DEFAULT_REPORT, *, run_tests: bool = True) -> dict[str, Any]:
    report = build_report(run_tests=run_tests)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--no-tests", action="store_true", help="only build the deterministic inventory")
    args = parser.parse_args(argv)
    report = write_report(args.output, run_tests=not args.no_tests)
    # stdout is deliberately JSON only, making this command pipe-safe.
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
