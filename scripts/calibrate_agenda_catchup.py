"""Paired local inbox observations at a one-second condition boundary."""
import argparse
from hashlib import sha256
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from s90_lanes.catchup_agenda import CatchUpAgenda
from s90_lanes.settled_agenda import Principal, SettledAgenda, provision_settled
from scripts.export_s90_matrix import publish_json

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "reports/s90-final/v3/AGENDA-CATCHUP-r81.json"
CASES = ("future", "added", "negative", "stopped", "full", "slow", "another_poll")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def encoded(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def trial(kind, implementation):
    with TemporaryDirectory() as tmp:
        data, host = (Path(tmp) / p for p in ("data", "host"))
        data.mkdir()
        host.mkdir()
        owner = Principal("case", "private")
        generation = provision_settled(data, host, owner)
        now = 10
        stop = Event()
        seen, waits = [], []
        db = implementation(data, host, generation, clock=lambda: now)
        peer = SettledAgenda(data, host, generation, clock=lambda: now)

        def add(task, when, end=12):
            peer.approve(owner, task, body=task, triggers=(when,), expires_utc=end, condition_id="free")

        add("first", 10)
        if kind != "added":
            add("second", 11, 14 if kind == "another_poll" else 12)
        if kind == "slow":
            add("urgent", 12, 13)

        def sample(batch):
            nonlocal now
            names = list(dict(batch.tasks))
            seen.append([batch.observed_utc, names])
            if len(seen) == 1:
                now = 11
                if kind == "added":
                    add("second", 11)
                if kind == "stopped":
                    peer.stop(owner, "second", reason="completed")
            if kind == "slow" and names == ["second"]:
                now = 13
            return batch.result(tuple(k for k in names if k == "first" or kind != "negative"), expires_utc=15)

        def wait(seconds):
            nonlocal now
            if seconds <= 0 or len(waits) >= 5:
                raise AssertionError("unexpected polling")
            waits.append(seconds)
            now += seconds

        with patch.object(stop, "wait", side_effect=wait):
            count = db.run_pending(owner, sample=sample, stop=stop,
                                   limit=1 if kind == "full" else 8, poll_seconds=1)
        tasks = ("first", "second", "urgent") if kind == "slow" else ("first", "second")
        observed = {}
        for task in tasks:
            receipt = peer.inspect(owner, task)
            if receipt.state == "delivered_local":
                notice = peer.read(owner, task)
                if notice.body != task or notice.receipt != receipt or receipt.coalesced != 1:
                    raise AssertionError("unverified notice")
            observed[task] = [receipt.state, receipt.settled_utc]
        if count != sum(state == "delivered_local" for state, _ in observed.values()):
            raise AssertionError("inbox count")
        return dict(count=count, seen=seen, waits=waits, observed=observed)


def validate(case, arm, row):
    if case not in CASES or arm not in ("catchup", "settled"):
        raise AssertionError("unrecognized panel")
    delivered = "delivered_local"
    observed = {"first": [delivered, 11], "second": ["expired", 12]}
    waits = [1]
    seen = [[10, ["first"]]]
    if case == "stopped":
        observed["second"] = ["completed", 11]
        waits = []
    elif case == "slow":
        observed["urgent"] = [delivered, 12]
        seen.append([12, ["urgent"]])
    elif case == "another_poll":
        observed["second"] = [delivered, 12]
        seen.append([12, ["second"]])
    elif arm == "catchup" and case in ("future", "added", "negative"):
        seen.append([11, ["second"]])
        if case != "negative":
            observed["second"] = [delivered, 11]
            waits = []
    expected = dict(count=sum(s == delivered for s, _ in observed.values()),
                    seen=seen, waits=waits, observed=observed)
    if encoded(expected) != encoded(row):
        raise AssertionError(f"unexpected observation or delivery for {case}/{arm}")


def panel(reverse=False):
    result = {}
    arms = {"settled": SettledAgenda, "catchup": CatchUpAgenda}
    for case in reversed(CASES) if reverse else CASES:
        result[case] = {}
        for arm in reversed(arms) if reverse else arms:
            row = trial(case, arms[arm])
            validate(case, arm, row)
            result[case][arm] = row
    return result


def audit(write):
    paths = ("scripts/export_s90_matrix.py", "s90_lanes/proactive.py", "s90_lanes/deadline_agenda.py", "s90_lanes/settled_agenda.py",
             "s90_lanes/catchup_agenda.py", "s90_lanes/test_catchup_agenda.py",
             "scripts/calibrate_agenda_catchup.py", "scripts/test_calibrate_agenda_catchup.py")
    if git("status", "--short", "--", *paths):
        raise ValueError("commit calibration inputs first")
    head = git("rev-parse", "HEAD")
    if write:
        if OUT.exists():
            raise FileExistsError(OUT)
        revision = head
    else:
        revision = json.loads(OUT.read_bytes())["source_commit"]
    if (not isinstance(revision, str) or len(revision) != 40 or not set(revision) <= set("0123456789abcdef")
            or git("diff", "--name-only", revision, "--", *paths)):
        raise ValueError("input revision drift")
    inputs = {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    rows = panel(reverse=not write)
    data = encoded(dict(schema="s90.agenda.catchup.calibration.v1", source_commit=revision, inputs=inputs,
                        parent="11e9e9f3cb3b", synthetic=True, host="NOT_RUN", rows=rows,
                        generation_calls=0, external_calls=0))
    if git("rev-parse", "HEAD") != head or git("status", "--short", "--", *paths):
        raise ValueError("late drift")
    if write:
        publish_json(OUT, data, create_only=True)
    if OUT.read_bytes() != data:
        raise ValueError("calibration evidence drift")
    for arm in ("settled", "catchup"):
        print(arm, sum(r[arm]["count"] for r in rows.values()), sum(len(r[arm]["seen"]) for r in rows.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    audit(cli.parse_args().write)
