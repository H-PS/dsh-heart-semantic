"""Compare a continuous shadow with each next delivery in a fresh interpreter."""
import argparse
from hashlib import sha256
from itertools import product
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory, NamedTemporaryFile
from time import perf_counter_ns, process_time_ns

from s90_integrated.schema import ContractError
from s90_lanes.personality import PersonalitySession
from scripts.replay_personality98 import BASIS, BINDING, STYLES, decision, session

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/s90-final/v3/PERSON98-r32.json"
SEEDS = (0, 37, 193)
CONFIG = dict(BINDING, zone="UTC", tokenizer="test-codepoints", count_tokens=len, budget_tokens=1024)


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def denied(call):
    try:
        call()
    except ContractError:
        return
    raise ValueError("expected rejection")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def cases(smoke):
    if smoke:
        return [(8, "expiry", True), (8, "revoke", False), (32, "replace", True)]
    return list(product((8, 32), ("keep", "expiry", "revoke", "replace"), (False, True)))


def deliveries(turns, mode, temporary):
    """Yield a complete host prefix and an independent expected expression."""
    messages, rows, activities = [], [], []

    def append(action, **changes):
        rows.append(decision(len(rows)+1, action, **changes))
        return dict(messages=messages.copy(), decisions=rows.copy(), through=len(rows),
                    now_utc=len(rows), activities=activities.copy())

    yield append("review", tone="plain", expires_utc=5 if mode == "expiry" else 400), None
    life = dict(scope="local-room", agent="assistant", audience="reader", id="reading")
    activities.append(dict(life, phase="completed", version=1, at_utc=2, allow_context=True,
                           life="今天翻完了一本游记。", mood="有些向往。", impact=0.5, origin="life.experienced"))
    for n in range(1, turns + 1):
        if n == 5:
            activities.append(dict(life, phase="withdrawn", version=2, at_utc=len(rows)+1))
            if mode == "revoke":
                yield append("revoke", review=1), None
            elif mode == "replace":
                yield append("review", tone="warm"), None
        work = n % 5 == 3
        brief = temporary and n % 5 in (2, 3)
        plain = work or mode == "keep" or n < (4 if mode == "expiry" else 5)
        occasion = "work" if work else "daily"
        expected = (occasion, "plain" if plain else "warm", "brief" if brief else "normal")
        text = ("🌱同事说：", "我喝了咖啡。", "我买了茶。", "说错了，我喝了果汁。", "后来呢？")[(n-1) % 5]
        messages.append(dict(scope="local-room", speaker="reader", id=str(n), version=1,
                             text=text, allow_context=True))
        yield append("turn", id=str(n), occasion=occasion, length="brief" if brief else None), expected
    yield append("retire"), None


def reference(directory, smoke):
    """The writer keeps checkpoint bytes in a private directory. Pins travel separately."""
    pins, expected = [], []
    turns = prefixes = life_uses = 0
    for case in cases(smoke):
        live, hashes, outputs = session(), [], []
        consumed = 0
        for args, axes in deliveries(*case):
            result = live.begin(**args)
            if axes is None:
                require(result is None, "control issued a packet")
            else:
                turns += 1
                selected, pas = result["selected"], result["shadow"]["pas"]
                require(tuple(selected[k] for k in ("occasion", "tone", "length")) == axes, "wrong style")
                require(pas["profiles"]["personality"]["text"] == BASIS + "\n" + STYLES[axes],
                        "publication drift")
                payload = json.loads(pas["packet"]["request_json"])
                require(payload["messages"] == [dict(role="user", content=args["messages"][-1]["text"])]
                        and pas["packet"]["generation_calls"] == 0, "changed message or generation")
                consumed += int(bool(pas["living"]))
            outputs.append(digest(result))
            if directory is not None:
                blob = live.checkpoint()
                (directory / str(prefixes)).write_bytes(blob)
                hashes.append(sha256(blob).hexdigest())
            prefixes += 1
        require(consumed == 1, "unexpected Life consumption")
        life_uses += consumed
        pins.append(hashes)
        expected.extend(outputs[1:])
    return dict(trajectories=len(pins), turns=turns, life_uses=life_uses, prefixes=prefixes,
                continuation_sha256=digest(expected)), pins


def worker(directory, pins, smoke):
    wall, cpu, continuations = [], [], []
    stale = retired = suppressed = 0
    start = perf_counter_ns()
    for case, hashes in zip(cases(smoke), pins, strict=True):
        batches = [args for args, _ in deliveries(*case)]
        for i, (args, pin) in enumerate(zip(batches, hashes, strict=True)):
            raw = (directory / str(len(wall))).read_bytes()
            if i:
                # Only the latest external pin differs from an otherwise valid old restore.
                old = (directory / str(len(wall)-1)).read_bytes()
                denied(lambda: PersonalitySession.restore(old, expected_sha256=pin, **CONFIG, **batches[i-1]))
                stale += 1
            tick = perf_counter_ns()
            begin = process_time_ns()
            live = PersonalitySession.restore(raw, expected_sha256=pin, **CONFIG, **args)
            cpu.append((process_time_ns()-begin)/1e6)
            wall.append((perf_counter_ns()-tick)/1e6)
            require(live.begin(**args) is None, "duplicate emitted on restart")
            suppressed += 1
            if i+1 < len(batches):
                continuations.append(digest(live.begin(**batches[i+1])))
            else:
                nxt = args["through"] + 1
                invalid = dict(args, decisions=args["decisions"] + [decision(nxt, "review", tone="warm")],
                               through=nxt, now_utc=nxt)
                denied(lambda: live.begin(**invalid))
                retired += 1
    def pct(series, fraction):
        return sorted(series)[ceil(fraction * len(series))-1]
    return dict(prefixes=len(wall), matches=len(continuations), continuation_sha256=digest(continuations),
                redeliveries_suppressed=suppressed, stale_pins_denied=stale, retirements_denied=retired,
                p50_ms=pct(wall,.50), p95_ms=pct(wall,.95), p99_ms=pct(wall,.99),
                cpu_p95_ms=pct(cpu,.95), cpu_p99_ms=pct(cpu,.99),
                checked_per_s=round(len(wall)*1e9/(perf_counter_ns()-start), 3),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def inputs():
    files = ("scripts/replay_personality98.py", "scripts/replay_personality_recovery.py",
             "scripts/test_replay_personality_recovery.py", "s90_lanes/personality.py",
             "s90_lanes/test_personality.py", "s90_lanes/test_personality_checkpoint.py",
             "s90_lanes/attested_prefix.py", "s90_lanes/affect/api.py", "s90_lanes/affect/session.py",
             "s90_lanes/affect/pas.py", "s90_lanes/integration/report_journal.py",
             "s90_lanes/integration/report_checkpoint.py", "baselines/s89_b/models/B.json")
    return {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in files}


def measure(smoke=False):
    runs = []
    with TemporaryDirectory() as path:
        controls, pins = reference(Path(path), smoke)
        for seed in (SEEDS[:1] if smoke else SEEDS):
            cmd = [sys.executable, "-B", "-m", "scripts.replay_personality_recovery", "--worker", path]
            start = perf_counter_ns()
            raw = subprocess.check_output(cmd, cwd=ROOT, timeout=90,
                input=json.dumps(dict(pins=pins, smoke=smoke)).encode(),
                env=dict(os.environ, PYTHONHASHSEED=str(seed)))
            runs.append(dict(json.loads(raw), seed=seed, cold_total_ms=(perf_counter_ns()-start)/1e6))
    return dict(schema="s90.person98.recovery.v1", host="NOT_RUN", model_blind="NOT_RUN",
                generation_calls=0, scope="synthetic single-writer restart, same monotonic domain",
                controls=controls, resources=runs, source_sha256=inputs(),
                source_commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip())


def verify(doc, smoke=False):
    require(doc["schema"] == "s90.person98.recovery.v1" and doc["host"] == doc["model_blind"] == "NOT_RUN"
            and doc["generation_calls"] == 0 and doc["source_sha256"] == inputs()
            and re.fullmatch("[0-9a-f]{40}", doc["source_commit"])
            and doc["scope"] == "synthetic single-writer restart, same monotonic domain", "invalid scope or source")
    controls = doc["controls"]
    groups = len(cases(smoke))
    turns = sum(total for total, _, _ in cases(smoke))
    n = turns + 2 * groups + sum(mode in ("revoke", "replace") for _, mode, _ in cases(smoke))
    require(controls["trajectories"] == controls["life_uses"] == groups
            and controls["turns"] == turns and controls["prefixes"] == n, "wrong denominators")
    require(tuple(r["seed"] for r in doc["resources"]) == (SEEDS[:1] if smoke else SEEDS), "missing process")
    for run in doc["resources"]:
        require(run["prefixes"] == run["redeliveries_suppressed"] == n
                and run["stale_pins_denied"] == run["matches"] == n - groups
                and run["retirements_denied"] == groups
                and run["continuation_sha256"] == controls["continuation_sha256"], "recovery diverged")
        stats = ("p50_ms","p95_ms","p99_ms","cpu_p95_ms","cpu_p99_ms","rss_kib","cold_total_ms","checked_per_s")
        require(all(type(run[k]) in (float, int) and isfinite(run[k]) and run[k] > 0 for k in stats)
                and run["p50_ms"] <= run["p95_ms"] <= run["p99_ms"] <= run["cold_total_ms"]
                and run["cpu_p95_ms"] <= run["cpu_p99_ms"], "inconsistent measurement")
    require(controls == reference(None, smoke)[0], "continuous control changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    for opt in ("smoke", "write", "check"):
        mode.add_argument("--"+opt, action="store_true")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(Path(args.worker), **json.load(sys.stdin))))
        return
    if args.write:
        require(not subprocess.check_output(["git","status","--short","--",*inputs()], cwd=ROOT),
                "commit study inputs before recording results")
    doc = json.loads(OUTPUT.read_bytes()) if args.check else measure(args.smoke)
    verify(doc, args.smoke)
    if args.write:
        with NamedTemporaryFile(dir=OUTPUT.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write((json.dumps(doc, sort_keys=True, indent=2)+"\n").encode())
        try:
            require(json.loads(temp.read_bytes()) == doc, "incomplete result")
            temp.chmod(0o644)
            temp.replace(OUTPUT)
        finally:
            temp.unlink(missing_ok=True)
    print(doc["controls"], {key:max(r[key] for r in doc["resources"])
                            for key in ("p95_ms", "p99_ms", "cpu_p95_ms", "cpu_p99_ms", "rss_kib")})


if __name__ == "__main__":
    main()
