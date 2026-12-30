"""Can a same-generation restore reopen a settled one-shot reminder?"""
from contextlib import closing
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sqlite3
from tempfile import TemporaryDirectory

from s90_lanes.deadline_agenda import DeadlineAgenda
from s90_lanes.proactive import provision
from scripts.export_s90_matrix import publish_json
from scripts.replay_agenda_runner import ROOT, OWNER, encode, require

OUTPUT = ROOT / "reports/s90-final/v3/AGENDA-BASE-r53.json"
EVENTS = ("steady", "completed", "revoked", "delivered_local")


def approve(agenda, task):
    return agenda.approve(OWNER, task, body=task, triggers=(10, 11, 11, 13),
                          expires_utc=15 if task == "plain" else 14,
                          condition_id=None if task == "plain" else "free")


def observed(path):
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        return [list(row) for row in db.execute("SELECT task,delivered,coalesced FROM inbox ORDER BY rowid")]


def case(event):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "queue"
        gen = provision(path, OWNER)
        agenda = DeadlineAgenda(path, gen, clock=lambda: 10)
        approve(agenda, "first")
        approve(agenda, "plain")
        snapshot = path.read_bytes()
        if event == "delivered_local":
            one, = agenda.tick(OWNER, satisfied=("free",), limit=1)
            require(one.task == "first", "wrong first delivery")
        elif event != "steady":
            agenda.stop(OWNER, "first", reason=event)
        original = agenda.inspect(OWNER, "first").state
        before = observed(path)
        require(original == ("pending" if event == "steady" else event)
                and before == ([["first", 10, 1]] if event == "delivered_local" else []), "wrong initial effect")
        path.write_bytes(snapshot)  # all SQLite connections have closed
        again = DeadlineAgenda(path, gen, clock=lambda: 11)
        effects = [receipt.task for receipt in again.tick(OWNER, satisfied=("free",))]
        after = observed(path)
        require(effects == ["first", "plain"] and after == [[k, 11, 2] for k in effects]
                and not again.pending(OWNER) and not again.tick(OWNER, satisfied=("free",)), "baseline changed")
        return dict(prior=original, original_inbox=before, restored_inbox=after,
                    late=int(original != "pending" and "first" in effects))


def measure():
    paths = ("s90_lanes/proactive.py", "s90_lanes/deadline_agenda.py", "scripts/replay_agenda_runner.py",
             "scripts/calibrate_agenda_settlement.py")
    return dict(schema="s90.agenda.restore.baseline.v1", parent="2cb99dc",
                inputs={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                cases=[case(event) for event in EVENTS])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    doc = measure()
    if args.write:
        publish_json(OUTPUT, encode(doc), create_only=True)
    require(OUTPUT.read_bytes() == encode(doc), "changed calibration")
    print([(x["prior"], x["late"], len(x["restored_inbox"])) for x in doc["cases"]])
