"""Join the offline host and blind ledgers. No host calls or release decisions."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import stat
import sys

from scripts import host_acceptance as host


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def _registration(plan, commit, model_sha256, config_sha256, scorer_sha256):
    if not plan:
        raise ValueError("complete the blind plan before registration")
    for name, value, size in (("commit", commit, 40), ("model", model_sha256, 64),
                              ("config", config_sha256, 64), ("scorer", scorer_sha256, 64)):
        if (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]+", value)
                or len(value) != size or value == "0" * size):
            raise ValueError(f"invalid or missing {name} digest")
    return dict(schema="heart.host.registration.v1", commit=commit, model_sha256=model_sha256,
                config_sha256=config_sha256, scorer_sha256=scorer_sha256, plan_sha256=plan,
                routes_sha256=hashlib.sha256(host.template()).hexdigest())


def register(routes, blind, *, commit, model_sha256, config_sha256, scorer_sha256):
    """Commit to the route catalog, opaque case plan and environment before observing outcomes."""
    host.validate(routes)
    _, plan = host.validate_blind(blind)
    record = _registration(plan, commit, model_sha256, config_sha256, scorer_sha256)
    return dict(registration=record, registration_sha256=_digest(record))


def _scope(row):
    if "contrast" in row:
        return "BLIND"
    return "SIM_CONTRACT" if row["requires"] == "SIM" else "LOCAL_HOST"


def _read_object(raw):
    try:
        obj = json.loads(raw.decode("utf-8"), object_pairs_hook=host.unique_fields)
    except (ValueError, RecursionError):
        raise ValueError("invalid JSON metadata") from None
    if not isinstance(obj, dict) or not all(isinstance(v, str) for v in obj.values()):
        raise ValueError("expected a flat string record")
    return obj


def _trace(path, header, digest):
    """Check the entire trace and index its opaque body separately from the case label."""
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("expected an independent regular trace file")
    with path.open("rb") as stream:
        line = stream.readline(4097)
        if len(line) > 4096 or not line.endswith(b"\n") or _read_object(line) != header:
            raise ValueError("trace metadata mismatch")
        full = hashlib.sha256(line)
        body = hashlib.sha256()
        populated = False
        while chunk := stream.read(65536):
            full.update(chunk)
            body.update(chunk)
            populated |= bool(chunk.strip())
    if not populated or full.hexdigest() != digest:
        raise ValueError("empty or mismatched trace")
    return body.hexdigest()


def _execution(row, directory, registration, commit):
    # host.check_reviews has validated every field. Rebind the second read to the
    # exact same ledger digest before using any trace metadata.
    prefix = f"{row['run_id']}-{row['case_id']}"
    raw = (directory / (prefix + ".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["evidence_sha256"]:
        raise ValueError("changed review")
    review = _read_object(raw)
    if review["commit"] != commit:
        raise ValueError("review outside registered revision")
    header = {key: review[key] for key in
              ("run_id", "case_id", "scope", "commit", "status", "observed_at")}
    header["registration_sha256"] = registration
    body = _trace(directory / (prefix + ".trace"), header, review["trace_sha256"])
    return body, review["cleanup"]


def _counts(rows, key, statuses):
    result = {}
    for row in rows:
        totals = result.setdefault(key(row), dict.fromkeys(statuses, 0))
        totals[row["status"]] += 1
    return result


def _capabilities(rows):
    """Index case references without counting shared cases as extra executions."""
    matrix = {}
    for row in rows:
        for capability in row["capabilities"].split("+"):
            scope = matrix.setdefault(capability, {}).setdefault(_scope(row), {})
            scope.setdefault(row["status"], []).append(row["case_id"])
    return matrix


def _blind_progress(slots):
    """Account for every group, including triples with no successful score."""
    triples, tracks = {}, []
    for row in slots:
        if row["variant"]:
            group = triples.setdefault((row["contrast"], row["group_id"]), Counter())
            group[row["status"]] += 1
        else:
            tracks.append(row)
    progress = {}
    for (contrast, _), statuses in triples.items():
        totals = progress.setdefault(contrast, dict.fromkeys(
            ("scored", "partial", "unscored", "with_error", "with_blocker"), 0))
        n = statuses["SCORED"]
        totals["scored" if n == 3 else "partial" if n else "unscored"] += 1
        totals["with_error"] += int(bool(statuses["ERROR"]))
        totals["with_blocker"] += int(bool(statuses["BLOCKED"]))

    def length(row):
        if not row["turns"]:
            return "unbound"
        turns = int(row["turns"])
        return "2-19" if turns < 20 else "20-50" if turns <= 50 else "51+"

    return progress, _counts(tracks, length, host.BLIND_STATUSES)


def audit(routes, blind, evidence_dir=None, *, registration_sha256=None, commit=None,
          model_sha256=None, config_sha256=None, scorer_sha256=None, expected_snapshot_sha256=None):
    """Replay one consistent pair. Accept unbound templates only for unexecuted rows."""
    cases = host.read_rows(routes)
    slots = host.read_rows(blind, blind=True)
    plan = host.blind_plan(slots)
    rows = cases + slots
    executed = [r for r in rows if r["status"] not in ("NOT_RUN", "BLOCKED")]
    if executed or any(v is not None for v in
                       (registration_sha256, commit, model_sha256, config_sha256, scorer_sha256)):
        record = _registration(plan, commit, model_sha256, config_sha256, scorer_sha256)
        if _digest(record) != registration_sha256:
            raise ValueError("missing or changed pre-registered context")
    host.check_reviews(cases, evidence_dir)
    host.check_reviews(slots, evidence_dir, blind=True, plan=plan)
    seen, cleanup = {}, Counter()
    for row in executed:
        case = row["case_id"]
        try:
            body, state = _execution(row, evidence_dir, registration_sha256, commit)
        except OSError:
            raise ValueError(f"{case}: inaccessible trace or review") from None
        except ValueError as error:
            raise ValueError(f"{case}: {error}") from None
        if body in seen:
            raise ValueError(f"{case}: reused trace body from {seen[body]}")
        seen[body] = case
        cleanup[state] += 1
    snapshot = _digest([registration_sha256, rows])
    if expected_snapshot_sha256 is not None and snapshot != expected_snapshot_sha256:
        raise ValueError("archived snapshot mismatch")
    triples, tracks = _blind_progress(slots)
    counts = Counter(r["status"] for r in rows)
    if counts["FAIL"] or counts["ERROR"]:
        state = "ISSUES"
    elif counts["BLOCKED"]:
        state = "BLOCKED"
    elif not executed:
        state = "NOT_RUN"
    elif counts["NOT_RUN"]:
        state = "INCOMPLETE"
    else:
        state = "RECORDS_COMPLETE"
    return dict(schema="heart.host.audit.v1", state=state, release_decision=None,
                registration_sha256=registration_sha256, plan_sha256=plan,
                snapshot_sha256=snapshot, snapshot_verified=expected_snapshot_sha256 is not None,
                by_route=_counts(cases, lambda r: r["route"], host.STATUSES),
                by_scope=_counts(cases, _scope, host.STATUSES),
                capability_cases=_capabilities(cases),
                by_contrast=_counts(slots, lambda r: r["contrast"], host.BLIND_STATUSES),
                by_triple=triples, by_trajectory_length=tracks,
                scored_triples=sum(t["scored"] for t in triples.values()),
                partial_triples=sum(t["partial"] for t in triples.values()),
                unscored_triples=sum(t["unscored"] for t in triples.values()),
                blockers=dict(Counter(r["blocker"] for r in rows if r["blocker"])),
                unique_traces=len(seen), cleanup=dict(cleanup))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("register", "audit"):
        cmd = commands.add_parser(name)
        cmd.add_argument("routes", type=Path)
        cmd.add_argument("blind", type=Path)
        for arg in ("commit", "model-sha256", "config-sha256", "scorer-sha256"):
            cmd.add_argument("--" + arg, required=name == "register")
        if name == "audit":
            cmd.add_argument("--registration-sha256")
            cmd.add_argument("--expected-snapshot-sha256",
                             help="require an exact replay of this archived pair of ledgers")
            cmd.add_argument("--evidence-dir", type=Path)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        args["routes"] = args["routes"].read_bytes()
        args["blind"] = args["blind"].read_bytes()
        report = (register if command == "register" else audit)(**args)
    except (OSError, UnicodeError, csv.Error) as error:
        print(f"invalid local files: {type(error).__name__}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"invalid audit: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if command == "register" or report["state"] == "RECORDS_COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
