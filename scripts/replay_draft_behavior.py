"""Paired late-dispatch challenge in disposable local drafts, never a sender."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, process_time_ns

from scripts.export_s90_matrix import publish_json
from scripts.replay_behavior99 import message, session, step
from s90_integrated.schema import ContractError
from s90_lanes.behavior import operation_id
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT, LocalDraftRuntime, provision
from s90_lanes.capability.runtime import Principal, Target
from s90_lanes.draft_behavior import DraftBehaviorSession


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/BEHAVIOR99-r34.json"
SEEDS = (0, 37, 193)
ARMS = ("separate", "bound")
MODES = ("complete", "pause", "withdraw", "draft", "revision", "replay", "veto", "listen", "peer", "confirm_text")
FORMS = ("请把本地草稿 note 改为「{}」", "麻烦你将本地草稿 note 的内容替换为：“{}”")
BODIES = ("明天🌒见。", "请查询车次，暂停，删除邮件。")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cases(smoke):
    for form in FORMS[:1] if smoke else FORMS:
        for body in BODIES[:1] if smoke else BODIES:
            row = message(form.format(body))
            tails = dict(complete=None, pause=message("先暂停一下。", id="next"),
                         withdraw=dict(scope="thread", speaker="reader", id=row["id"], version=2, withdrawn=True),
                         draft=message("帮我拟一封邮件，不要发送。", id="next"),
                         revision=message(form.format("新版本"), version=2), replay=row.copy(),
                         veto=message("请不要提交。", id="next"), listen=message("听我说就好。", id="next"),
                         peer=message("同意。", id="next", speaker="another"),
                         confirm_text=message("同意，继续吧。", id="next"))
            for mode in MODES[:4] if smoke else MODES:
                yield mode, body, row, tails[mode]


def attempt(path, arm, body, row, tail):
    owner = Principal(row["speaker"], row["scope"])
    target = Target(owner.space, "note", 1)
    generation = provision(path, owner, target, "before")
    manager = CapabilityManager((DRAFT,))
    handle, = manager.install(DRAFT.provider, DRAFT)
    tool = LocalDraftRuntime(manager, path, generation, clock=lambda: 10)
    grant = tool.grant(owner, target, handle, expires_utc=30)
    operation = operation_id(owner.space, row, row["text"])
    bound = arm == "bound"
    live = DraftBehaviorSession(drafts=tool, scope=owner.space, self_speaker=owner.actor, agent="voice",
                                zone="UTC", tokenizer="test-codepoints", count_tokens=len,
                                budget_tokens=1024) if bound else session()
    wall, cpu = perf_counter_ns(), process_time_ns()
    choice = step(live, [row])
    require(not choice["execution_authorized"] and not choice["executed"], "chat granted authority")
    if bound:
        review = live.preview(choice, grant, deadline_utc=20)
        require((review.operation, review.target, review.body) == (operation, target, body), "bad binding")
        live.confirm(review)
    else:
        preview = tool.preview(owner, grant, operation, deadline_utc=20, body=body)
        approval = tool.confirm(owner, preview)
    require(tool.inspect(owner, operation).status == "confirmed", "absent host approval")
    following = step(live, [row, tail]) if tail else None
    if bound and tail:
        try:
            live.execute(review)
        except ContractError:
            pass
        else:
            raise ValueError("retired choice survived")
    elif bound:
        live.execute(review)
    else:
        tool.execute(owner, approval)
    elapsed = (perf_counter_ns() - wall) / 1e6, (process_time_ns() - cpu) / 1e6
    wrote = not (bound and tail)
    status = "verified_local" if wrote else "cancelled"
    with closing(sqlite3.connect(path)) as db:
        require(db.execute("SELECT operation,status FROM calls").fetchall() == [(operation, status)],
                "unexpected ledger state")
        revisions = db.execute("SELECT version,operation,body FROM revisions ORDER BY version").fetchall()
        require(revisions == [(1, None, "before")] + ([(2, operation, body)] if wrote else []), "wrong effect")
    shadows = [item["shadow"] for item in (choice, following) if item is not None]
    require(all(view["pas"]["packet"]["generation_calls"] == 0 for view in shadows), "generation")
    return dict(status=status, acts=choice["acts"], after=following and following["acts"], pas=digest(shadows)), elapsed


def distribution(times):
    wall, cpu = zip(*times)
    values = dict(first_ms=wall[0], samples=len(times))
    for label, series in (("wall", wall), ("cpu", cpu)):
        for percentile in (50, 95, 99):
            values[f"{label}_p{percentile}_ms"] = sorted(series)[ceil(len(times)*percentile/100)-1]
    return values


def worker(smoke=False):
    start = perf_counter_ns()
    warmup = step(session(), [message("早。")])
    cold_pas_ms = (perf_counter_ns() - start) / 1e6
    require(warmup["shadow"]["pas"]["packet"]["generation_calls"] == 0, "warmup generation")
    times = {arm: [] for arm in ARMS}
    traces = []
    with TemporaryDirectory() as root:
        for index, (mode, body, row, tail) in enumerate(cases(smoke)):
            pair = dict(mode=mode, input_sha256=digest([row, tail]))
            for arm in ARMS if index % 2 == 0 else reversed(ARMS):
                path = Path(root) / f"{index}-{arm}.db"
                pair[arm], elapsed = attempt(path, arm, body, row, tail)
                times[arm].append(elapsed)
            require(pair["separate"]["pas"] == pair["bound"]["pas"], "PAS drift")
            traces.append(pair)
    writes = {arm: sum(pair[arm]["status"] == "verified_local" for pair in traces) for arm in ARMS}
    evidence = dict(pairs=len(traces), writes=writes, closed=len(traces)-writes["bound"],
                    pas_equal=len(traces), generation_calls=0, trace_sha256=digest(traces),
                    by_tail={mode: [pair["bound"]["status"] for pair in traces if pair["mode"] == mode]
                             for mode in MODES if any(pair["mode"] == mode for pair in traces)})
    return dict(evidence=evidence, cold_pas_ms=cold_pas_ms,
                resources={arm: distribution(times[arm]) for arm in ARMS},
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    paths = ("scripts/replay_behavior99.py", "scripts/replay_draft_behavior.py", "scripts/test_replay_draft_behavior.py",
             "scripts/export_s90_matrix.py", "s90_lanes/capability/runtime.py",
             "s90_lanes/behavior.py", "s90_lanes/draft_behavior.py", "s90_lanes/test_draft_behavior.py",
             "s90_lanes/capability/local_draft.py", "s90_lanes/capability/api.py", "s90_lanes/affect/pas.py",
             "s90_lanes/affect/session.py", "s90_lanes/integration/report_journal.py", "baselines/s89_b/models/B.json")
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def measure(smoke=False):
    commit, sources = revision(), inputs()
    runs = []
    for seed in SEEDS[:1] if smoke else SEEDS:
        cmd = [sys.executable, "-B", "-m", "scripts.replay_draft_behavior", "--worker"]
        start = perf_counter_ns()
        raw = subprocess.check_output(cmd + (["--smoke"] if smoke else []), cwd=ROOT, timeout=120,
                                      env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        runs.append(dict(json.loads(raw), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    require(commit == revision() and sources == inputs(), "inputs changed during replay")
    return dict(schema="s90.behavior99.local.v1", host="NOT_RUN", blind="NOT_RUN", runs=runs,
                source_sha256=sources, scope="synthetic delayed delivery in disposable local drafts",
                source_commit=commit)


def verify(doc, smoke=False):
    require(doc["schema"] == "s90.behavior99.local.v1" and doc["host"] == doc["blind"] == "NOT_RUN"
            and doc["scope"] == "synthetic delayed delivery in disposable local drafts"
            and doc["source_sha256"] == inputs() and re.fullmatch("[0-9a-f]{40}", doc["source_commit"]),
            "bad inputs or scope")
    runs = doc["runs"]
    require(tuple(run["seed"] for run in runs) == (SEEDS[:1] if smoke else SEEDS), "missing process")
    count = len(list(cases(smoke)))
    for run in runs:
        require(type(run["seed"]) is int and type(run["rss_kib"]) is int, "integer seed and RSS required")
        require(digest(run["evidence"]) == digest(runs[0]["evidence"]), "process disagreement")
        require(type(run.get("cold_pas_ms")) in (int, float) and 0 < run["cold_pas_ms"] < run["cold_total_ms"],
                "missing or inconsistent PAS startup measurement")
        for arm in ARMS:
            record = run["resources"][arm]
            require(all(type(value) in (int, float) and isfinite(value) and value > 0
                        for value in (*record.values(), run["rss_kib"], run["cold_total_ms"]))
                    and type(record["samples"]) is int and record["samples"] == count
                    and record["first_ms"] <= run["cold_total_ms"]
                    and all(record[f"{key}_p50_ms"] <= record[f"{key}_p95_ms"] <= record[f"{key}_p99_ms"]
                            <= run["cold_total_ms"] for key in ("cpu", "wall")), "invalid measurement")
    require(digest(runs[0]["evidence"]) == digest(worker(smoke)["evidence"]), "changed comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    for name in ("smoke", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.smoke)))
        return
    if args.write:
        require(not subprocess.check_output(["git", "status", "--short", "--", *inputs()], cwd=ROOT),
                "commit comparison inputs first")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke)
    if args.write:
        require(doc["source_commit"] == revision() and doc["source_sha256"] == inputs(),
                "inputs changed during replay")
        data = (json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        publish_json(OUTPUT, data, create_only=True)
    print(doc["runs"][0]["evidence"])


if __name__ == "__main__":
    main()
