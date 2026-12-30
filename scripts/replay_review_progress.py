"""Crash before or after an actual group observation write, then reopen the private review."""
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.feedback_watermark import provision
from scripts.calibrate_evolution_feedback import NOW, REVIEWER
from scripts.calibrate_evolution_group import journal, revoked, roster
from scripts.feedback_group_cases import counts
from scripts import paired_projection as paired
from scripts import replay_evolution_group as group
from scripts import replay_evolution_group_exit as parent

MODULE = "scripts.replay_review_progress"
OUTPUT = paired.REPORTS / "v3/EVOLUTION-GROUP-PROGRESS-r73.json"
CHANGES = ("neither", "peer", "clock", "both")
CODES = {"before": 85, "after": 86}
META = dict(parent="7299f82", mechanism="EVOLUTION-GROUP", host="NOT_RUN",
            scope="local synthetic two-reader observations, volatile editions",
            primary="acceptance of old cut on reopen after committed change",
            timing="recovery calls after opening the review, no child or store setup",
            external_calls=0, generation_calls=0)


def files():
    return [*group.files(), "scripts/replay_evolution_group_exit.py",
            "scripts/replay_review_progress.py", "scripts/test_replay_review_progress.py"]


def _delivery(change):
    rows = journal()
    if change in ("peer", "both"):
        rows = revoked(rows, "right")
    return rows, NOW + int(change in ("clock", "both"))


def _read(book, delivery, command=None):
    rows, now = delivery
    return book.project(rows, through=counts(rows), now_utc=now, command=command)


def _child(root, change, boundary):
    creation, _, book, publish = parent._prepare(root / "group.db", "group")
    original = book._pin._transaction

    @contextmanager
    def interrupt():
        with original() as state:
            db = state[0]
            before = db.total_changes
            yield state
            # Reaching this line proves that UPDATE returned, while the
            # underlying transaction still owns the commit decision.
            delta = db.total_changes - before
            paired.require(db.in_transaction and delta == int(change != "neither"),
                           "unexpected observation write count")
            (root / "trial.json").write_bytes(paired.encode(dict(
                creation=creation, publish=publish, changed=delta)))
            if boundary == "before":
                os._exit(CODES[boundary])
        os._exit(CODES[boundary])

    with patch.object(book._pin, "_transaction", interrupt):
        _read(book, _delivery(change), publish)
    raise AssertionError("missed observation exit")


def _pinned(root, data):
    return parent._open(root / "group.db", data["creation"], "group")


def _fresh(root, _data):
    # Isolated loss control. Never modify or replace the real progress file.
    path = root / "other.db"
    creation = provision(path, **roster())
    book = parent._open(path, creation, "group")
    _read(book, _delivery("neither"))
    return parent._open(path, creation, "group")


def _denied(book, delivery, command, expected):
    try:
        _read(book, delivery, command)
    except ContractError as exc:
        if str(exc) != expected:
            raise
        return True
    return False


def _recover(book, latest, previous):
    old_allowed = not _denied(book, _delivery("neither"), None,
                              "incomplete or stale review group")
    pending = _read(book, latest)
    paired.require(len(pending["pending"]) == 1, "lost pending proposal")
    publish = dict(action="publish", proposal=pending["pending"][0]["id"],
                   reviewer=REVIEWER, review_session=pending["review_session"])
    paired.require(dict(previous, review_session=publish["review_session"]) == publish,
                   "old command changed beyond session")
    wrong = _denied(book, latest, previous, "wrong review session")
    unapproved = _denied(book, latest, publish, "approved review required")
    paired.require(wrong and unapproved, "approval survived reopen")
    reviewed = _read(book, latest, dict(publish, action="review", decision="approve"))
    released = _read(book, latest, publish)
    duplicate = _denied(book, latest, publish, "approved review required")
    final = _read(book, latest)
    versions = [v["current"]["revision"] for v in (pending, reviewed, released, final)]
    paired.require(duplicate and versions == [1, 1, 2, 2], "publication count")
    return dict(old_allowed=old_allowed, revisions=versions, wrong_session_rejected=wrong,
                unapproved_rejected=unapproved, duplicate_rejected=duplicate)


def trial(change, boundary, seed, timer=None, reverse=False):
    paired.require(change in CHANGES and boundary in CODES, "unknown trial")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        child = subprocess.run(
            [sys.executable, "-B", "-m", MODULE, "--child", directory, change, boundary],
            cwd=paired.ROOT, timeout=30, capture_output=True,
            env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        paired.require(child.returncode == CODES[boundary] and not child.stdout and not child.stderr,
                       f"unexpected exit at {change}/{boundary}: {child.returncode}")
        data = json.loads((root / "trial.json").read_bytes())
        paired.require(data["changed"] == int(change != "neither"), "missing update")
        result = dict(change=change, boundary=boundary, exit_code=child.returncode,
                      changed=data["changed"])
        arms = [("pinned", _pinned), ("fresh", _fresh)]
        latest = _delivery(change)
        if reverse:
            arms.reverse()
        for arm, reopen in arms:
            book = reopen(root, data)
            recover = partial(_recover, book, latest, data["publish"])
            row = recover() if timer is None else timer.measure(arm, recover)
            allowed = arm == "fresh" or boundary == "before" or change == "neither"
            paired.require(row["old_allowed"] == allowed, "unexpected decision on old cut")
            result[arm] = row
        return result


def panel(smoke):
    choices = ("neither", "both") if smoke else CHANGES
    return [(change, boundary) for change in choices for boundary in CODES]


def samples(smoke):
    return {arm: len(panel(smoke)) for arm in ("pinned", "fresh")}


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    cases = panel(smoke)
    proof = {}
    for i, (change, boundary) in enumerate(reversed(cases) if reverse else cases):
        proof[f"{change}:{boundary}"] = trial(change, boundary, seed, timer, bool(i % 2))
    return proof, timer.report()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        _child(Path(sys.argv[2]), *sys.argv[3:])
    else:
        paired.main(MODULE, META, OUTPUT, files, measure, samples)
