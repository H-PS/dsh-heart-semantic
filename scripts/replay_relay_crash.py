"""Restart a quiet, local draft history after the PAS writer exits without cleanup."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from scripts.export_s90_matrix import publish_json
from scripts.replay_personality_epoch import git
from scripts import replay_relay_history as history
from scripts.replay_draft_behavior import BODIES, FORMS, digest, message
from scripts.replay_draft_relay import OPTIONS, OWNER, ROOT, TARGET, require
from s90_integrated.schema import ContractError
from s90_lanes import draft_relay
from s90_lanes.affect.test_pas import profile, withdraw as retract
from s90_lanes.capability.api import CapabilityManager
from s90_lanes.capability.local_draft import DRAFT
from s90_lanes.pinned_relay import PinnedRelay, PinnedRelaySession, RelayBinding, provision_pair


def connect(folder, binding):
    manager = CapabilityManager((DRAFT,))
    manager.install(DRAFT.provider, DRAFT)
    return PinnedRelay(folder/"data", folder/"host", binding, OWNER, manager, clock=lambda: 10)


def writer(folder, binding, rows, profiles, advance):
    """Publish a quiet record to the parent and stop at one of two ordinal boundaries."""
    relay = connect(Path(folder), RelayBinding(**binding))
    live = PinnedRelaySession(relay, **OPTIONS)
    for i in range(1, 4):
        live.begin(rows[:i], ordinal=i, activities=[], profiles=profiles, now_utc=10)
    raw = live.checkpoint()
    path = Path(folder)/"data"/"history"
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    # Simulated independent keeper. Do not derive the expected value from recovery input.
    with (Path(folder)/"host"/"history.digest").open("xb") as keeper:
        keeper.write(sha256(raw).digest())
        keeper.flush()
        os.fsync(keeper.fileno())
    if advance:
        relay.advance(4)
        os._exit(74)
    os._exit(73)


def continue_session(live, rows, text, withdraw):
    ordinal = 3

    def step(extra=None):
        nonlocal ordinal
        ordinal += 1
        if extra is not None:
            rows.append(extra)
        view = live.begin(rows, ordinal=ordinal, activities=[], profiles=[], now_utc=10)
        if view is not None:
            require(not view["executed"] and not view["execution_authorized"]
                    and view["shadow"]["pas"]["packet"]["generation_calls"] == 0, "authority leak")
        return view

    duplicate = step()
    if withdraw:
        require(step(dict(scope="thread", speaker="reader", id="header", version=2,
                          withdrawn=True)) is None, "unexpected control")
    revised = step(dict(rows[1], version=2))
    fresh = step(message(text, id="fresh"))
    return dict(replayed=duplicate is not None,
                remembered=revised.get("tool_restriction", {}).get("source", False) is None,
                revised=list(revised["acts"]), fresh=list(fresh["acts"]),
                revised_edit="local_edit" in revised, fresh_edit="local_edit" in fresh,
                decisions=digest([revised, fresh]))


def refused(call):
    try:
        call()
    except ContractError as exc:
        return str(exc)
    raise ValueError("unexpected recovery")


def matches(raw, current, clock):
    from s90_lanes.integration.focus_checkpoint import _encode

    expected = json.loads(raw)
    report = json.loads(expected["pas"]["report"])
    if report["watermark"] > clock:
        return False
    report["watermark"] = clock
    expected["pas"]["report"] = _encode(report).decode()
    return current == draft_relay._encode(expected)


def round_trip(live, raw):
    # The journal samples the clock on each export. Check the actual sampled
    # value independently of the serialized result and compare every byte.
    current = live.checkpoint()
    return matches(raw, current, live._local._session._pas._living._reports._watermark)


def story(form, body, withdraw, speaker, fault=None):
    require(fault in (None, "advanced", "missing_profile"), "unknown boundary")
    text = FORMS[form].format(BODIES[body])
    rows = [message("下一条只用来校对。", id="header"), message(text, id="edit"),
            message("旁话。", speaker=speaker, id="aside")]
    profiles = []
    if fault == "missing_profile":
        old = profile(audience="reader", at_utc=5)
        profiles = [old, retract(old)]
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        data, host = folder/"data", folder/"host"
        data.mkdir()
        host.mkdir()
        binding = provision_pair(data, host, OWNER, TARGET, "before")
        task = dict(folder=directory, binding=asdict(binding), rows=rows, profiles=profiles,
                    advance=fault == "advanced")
        job = subprocess.run([sys.executable, "-B", "-m", "scripts.replay_relay_crash", "--writer"],
                             cwd=ROOT, input=json.dumps(task), text=True, capture_output=True, timeout=45)
        require(job.returncode == (74 if task["advance"] else 73) and not job.stdout and not job.stderr,
                f"writer did not stop at requested boundary ({job.returncode})")
        raw = (data/"history").read_bytes()
        anchor = (host/"history.digest").read_bytes().hex()
        relay = connect(folder, binding)

        def restore(record, current):
            return PinnedRelaySession.restore(record, relay, expected_sha256=anchor, messages=rows,
                                              activities=[], profiles=current, ordinal=3,
                                              now_utc=10, **OPTIONS)

        if fault:
            reason = refused(lambda: restore(raw, profiles[:1]))
            with relay._head() as (_, state):
                head = state["ordinal"]
            repaired = False
            if fault == "missing_profile":
                repaired = round_trip(restore(raw, profiles), raw)
            return dict(writer_exit=job.returncode, refusal=reason, head=head, repaired=repaired)
        state = json.loads(raw)
        require("edit" in state["text_only_ids"], "missing proofreading restriction")
        state["text_only_ids"].remove("edit")
        altered = refused(lambda: restore(draft_relay._encode(state), profiles))
        live = restore(raw, profiles)
        require(round_trip(live, raw), "round trip changed history")
        result = continue_session(live, rows, text, withdraw)
        return dict(writer_exit=job.returncode, continued=result, altered=altered)


FAULTS = dict(advanced=dict(refusal="superseded draft delivery", writer_exit=74, head=4, repaired=False),
              missing_profile=dict(refusal="wrong draft relay profile prefix", writer_exit=73,
                                   head=3, repaired=True))
OUT = history.OUTPUT.with_name("RELAY-HISTORY-r68.json")
SCOPE = dict(history.SCOPE, schema="s90.relay.history.crash.v1", cases=history.panel(False),
             parent="R61 continuous replay", writer="abrupt exit after checkpoint or next ordinal",
             timing="worker wall ns including 18 child processes, peak worker and child RSS in KiB",
             limitations="single clock domain and local simulated keeper, no power loss or cross-host test")


def score(rows, reference, faults):
    require(history.encoded(faults) == history.encoded(FAULTS), "wrong boundary result")
    for row, control in zip(rows, reference, strict=True):
        expected = dict(writer_exit=73, continued=control, altered="wrong draft relay checkpoint")
        require(history.encoded(row) == history.encoded(expected), "restart mismatch")
        require(control["replayed"] is False and control["remembered"] is True
                and control["revised_edit"] is False and control["revised"] == ["clarify"]
                and control["fresh_edit"] is True and control["fresh"] == ["tool_request"],
                "invalid continuous control")
    require(bool(rows), "empty replay")
    return dict(matched=len(rows), altered_refused=sum(bool(r["altered"]) for r in rows),
                replayed=sum(r["continued"]["replayed"] for r in rows),
                revised_edits=sum(r["continued"]["revised_edit"] for r in rows),
                fresh_edits=sum(r["continued"]["fresh_edit"] for r in rows))


def worker():
    wall = perf_counter_ns()
    rows = [story(*case) for case in history.panel(False)]
    faults = {case: story(0, 0, True, "reader", fault=case) for case in FAULTS}
    return dict(seed=int(os.environ["PYTHONHASHSEED"]), rows=rows, faults=faults,
                wall_ns=perf_counter_ns()-wall, rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def controls():
    return [history.attempt(f, b, w, "continuous", speaker)[0]
            for f, b, w, speaker in history.panel(False)]


def inputs():
    files = history.inputs()
    for name in ("scripts/replay_relay_crash.py", "scripts/test_relay_crash.py",
                 "scripts/replay_personality_epoch.py", "s90_lanes/integration/focus_checkpoint.py"):
        files[name] = sha256((ROOT/name).read_bytes()).hexdigest()
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    for name in ("writer", "worker", "write", "check"):
        mode.add_argument("--" + name, action="store_true")
    args = cli.parse_args()
    if args.writer:
        writer(**json.load(sys.stdin))
    if args.worker:
        print(history.encoded(worker()).decode(), end="")
        return
    head, files = git("rev-parse", "HEAD"), inputs()
    require(not git("status", "--short", "--", *files), "uncommitted replay inputs")
    if args.write:
        require(not OUT.exists(), "archive already exists")
        revision, runs = head, []
        for seed in history.SEEDS:
            raw = subprocess.check_output([sys.executable, "-B", "-m", "scripts.replay_relay_crash", "--worker"],
                                          cwd=ROOT, timeout=240, env=dict(os.environ, PYTHONHASHSEED=str(seed)))
            runs.append(json.loads(raw))
    else:
        doc = json.loads(OUT.read_bytes())
        revision, runs = doc["source_commit"], doc["runs"]
    require(type(revision) is str and len(revision) == 40 and set(revision) <= set("0123456789abcdef")
            and not git("diff", "--name-only", revision, "--", *files), "input revision drift")
    reference = controls()
    if args.check:
        # Exercise all crash points again, independently of archived rows.
        replayed = [story(*case) for case in history.panel(False)]
        score(replayed, reference, {case: story(0, 0, True, "reader", fault=case) for case in FAULTS})
    for run, seed in zip(runs, history.SEEDS, strict=True):
        require(set(run) == {"seed", "rows", "faults", "wall_ns", "rss_kib", "child_kib"}
                and type(run["seed"]) is int and run["seed"] == seed
                and all(type(run[k]) is int and run[k] > 0 for k in ("wall_ns", "rss_kib", "child_kib")),
                "invalid process evidence")
        summary = score(run["rows"], reference, run["faults"])
        print(seed, summary, round(run["wall_ns"]/1e9, 3), run["rss_kib"], run["child_kib"])
    data = history.encoded(dict(SCOPE, source_commit=revision, inputs=files, reference=reference,
                                runs=runs, summary=summary))
    require(files == inputs() and head == git("rev-parse", "HEAD"), "late input drift")
    if args.write:
        publish_json(OUT, data, create_only=True)
    require(OUT.read_bytes() == data, "noncanonical evidence")


if __name__ == "__main__":
    main()
