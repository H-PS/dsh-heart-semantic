"""Compare uninterrupted, observation-only and journaled reviews on exact redelivery."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes import review_journal as ledger
from s90_lanes.evolution_group import GroupFeedbackEvolution
from s90_lanes.feedback_watermark import provision
from scripts import paired_projection as paired
from scripts.calibrate_evolution_feedback import BASE, DAY, NOW, REVIEWER
from scripts.calibrate_evolution_group import journal, revoked, roster
from scripts.feedback_group_cases import counts as lengths
from scripts.paired_projection import digest, require
from scripts.replay_evolution_group import files as group_files, selection


MODULE = "scripts.replay_review_journal"
OUTPUT = paired.REPORTS / "v3/REVIEW-JOURNAL-r84.json"
ARMS = ("steady", "fresh", "journal")
REVISIONS = dict(approved=1, published=2, manual=3, withdrawn=3, rejected=1, expired=3, peer=2)
EXITS = {"before": 87, "after": 88}
PRIOR = {"approve": 1, "publish": 2, "rollback": 3, "withdraw": 3}
META = dict(parent="f88812cffa72", mechanism="REVIEW-JOURNAL", host="NOT_RUN",
            primary="edition mismatch after reopening against uninterrupted current",
            scope="fixed local members, synthetic annotated feedback and explicit commands",
            timing="complete trajectory including reader construction and reopen, excluding provisioning",
            external_calls=0, generation_calls=0)


def files():
    return [*group_files(), "s90_lanes/review_journal.py", "s90_lanes/test_review_journal.py",
            "scripts/replay_review_journal.py", "scripts/test_replay_review_journal.py"]


def _setup(root, names, audience, persist):
    binding = dict(roster(names), audience=audience, reviewer=REVIEWER,
                   initial_traits=BASE["initial_traits"])
    progress = root / "progress"
    creation = provision(progress, **roster(names))
    data = dict(creation=creation, binding=binding)
    if persist:
        key, floor = ledger.provision_journal(root / "editions", progress, creation, **binding)
        data.update(key=key, floor=floor)
    return data


def _fresh(root, data):
    return GroupFeedbackEvolution(root / "progress", data["creation"], **data["binding"])


def _open_journal(root, data):
    return ledger.JournaledReview(root / "editions", data["key"], root / "progress",
                                  data["creation"], floor=data["floor"], **data["binding"])


def _reopen(root, data, state):
    # The old writer might still exist. Opening must fence it even on a read.
    return _open_journal(root, dict(data, floor=state["receipt"]))


def _read(book, rows, cmd=None, now=NOW):
    return book.project(rows, through=lengths(rows), now_utc=now, command=cmd)


def _blocked(book, rows, command, now):
    try:
        _read(book, rows, command, now)
    except ContractError as exc:
        require(str(exc) in {"approved review required", "missing independent support",
                             "invalid command or reviewer"}, "unexpected denial")
        return True
    return False


def _rollback(state):
    return dict(action="rollback", edition="edition-1", reviewer=REVIEWER,
                review_session=state["review_session"])


def _flow(root, data, arm, rows, latest, now, case):
    book = (_open_journal if arm == "journal" else _fresh)(root, data)
    choice = selection(_read(book, rows))
    decision = "reject" if case == "rejected" else "approve"
    state = _read(book, rows, dict(choice, action="review", decision=decision))
    publish = dict(choice, action="publish")
    if case not in ("approved", "rejected"):
        state = _read(book, rows, publish)
    if case == "manual":
        state = _read(book, rows, _rollback(state))
    if arm == "journal":
        book = _reopen(root, data, state)
    elif arm == "fresh":
        book = _fresh(root, data)
    result = _read(book, latest, now=now)
    cmd = dict(publish, review_session=result["review_session"])
    if arm == "steady" and case == "approved":
        cmd["reviewer"] = "other"  # An unspent approval is valid on this arm only.
    blocked = _blocked(book, latest, cmd, now)
    repeated = _read(book, latest, now=now)
    require(repeated["current"] == result["current"], "edition changed on reread")
    current = result["current"]
    return dict(edition=digest(current), revision=current["revision"], reason=current.get("reason"),
                pending=len(result["pending"]), blocked=blocked)


def validate(row):
    case = row["case"]
    revision = REVISIONS[case]
    reason = {"manual": "manual", "withdrawn": "support_retired", "expired": "support_retired"}.get(case)
    require(row["journal"]["edition"] == row["steady"]["edition"], "edition mismatch")
    require((row["fresh"]["edition"] == row["steady"]["edition"]) == (revision == 1),
            "observation control drift")
    for arm in ARMS:
        state = row[arm]
        require(state["blocked"] is True, "unauthorized publication")
        require(state["revision"] == (1 if arm == "fresh" else revision)
                and state["reason"] == (None if arm == "fresh" else reason), "revision mismatch")
        pending = case not in ("withdrawn", "expired") if arm == "fresh" else (
            arm == "journal" and case == "approved")
        require(state["pending"] == int(pending), "pending mismatch")


def compare(names, reader, case, *, reverse=False, timer=None, rotate=0):
    rows = journal(names)
    peer = names[-1] if reader == names[0] else names[0]
    latest = revoked(rows, reader if case == "withdrawn" else peer) if case in ("withdrawn", "peer") else rows
    now = 30*DAY if case == "expired" else NOW
    row = dict(size=len(names), reader=reader, case=case, input=digest([reader, rows, latest, now, case]))
    arms = ARMS[rotate:] + ARMS[:rotate]
    for arm in reversed(arms) if reverse else arms:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = _setup(root, names, reader, arm == "journal")
            def operation():
                return _flow(root, data, arm, rows, latest, now, case)
            row[arm] = timer.measure(arm, operation) if timer else operation()
    validate(row)
    return row


def check_exit(action, boundary, written, revision, published_again):
    committed = int(boundary == "after")
    require(written == PRIOR[action] + committed, "journal write count")
    expected = dict(approve=1, publish=1+committed, rollback=2+committed, withdraw=3)
    require(revision == expected[action] and published_again is False, "wrong recovery")


def child(root, action, boundary):
    rows = journal()
    data = _setup(root, ("left", "right"), "left", True)
    book = _open_journal(root, data)
    state = _read(book, rows)
    choice = selection(state)
    approve = dict(choice, action="review", decision="approve")
    publish = dict(choice, action="publish")
    if action != "approve":
        state = _read(book, rows, approve)
    if action in ("rollback", "withdraw"):
        state = _read(book, rows, publish)
    command = dict(approve=approve, publish=publish, rollback=_rollback(state), withdraw=None)[action]
    if action == "withdraw":
        rows = revoked(rows, "left")
    # Retain only the last returned receipt, never the in-flight result.
    data.update(floor=state["receipt"], proposal=choice["proposal"])
    (root / "host.json").write_bytes(paired.encode(data))
    original = ledger._database

    @contextmanager
    def interrupt(path):
        with original(path) as db:
            yield db
            if not db.total_changes:
                return
            require(db.in_transaction and db.total_changes == 1 and path == root / "editions",
                    "expected a single uncommitted journal update")
            if boundary == "before":
                os._exit(EXITS[boundary])
        os._exit(EXITS[boundary])

    with patch.object(ledger, "_database", interrupt):
        _read(book, rows, command)
    raise AssertionError("missed edition exit")


def recover(root, action, boundary):
    data = json.loads((root / "host.json").read_bytes())
    book = _open_journal(root, data)
    with ledger._store(root / "editions", book._identity, data["floor"]) as (_, _, events):
        size = len(events)
    rows = journal()
    if action == "withdraw":
        rows = revoked(rows, "left")
        try:
            _read(book, journal())
        except ContractError as exc:
            require(str(exc) == "incomplete or stale review group", "wrong stale denial")
        else:
            raise ValueError("old input accepted")
    state = _read(book, rows)
    again = dict(proposal=data["proposal"], action="publish", reviewer=REVIEWER,
                 review_session=state["review_session"])
    revision = state["current"]["revision"]
    check_exit(action, boundary, size, revision, not _blocked(book, rows, again, NOW))
    last = _read(_reopen(root, data, state), rows)
    require(last["current"] == state["current"], "second reopen drift")
    return dict(action=action, boundary=boundary, exit=EXITS[boundary], events=size,
                revision=revision, edition=digest(state["current"]), duplicate_blocked=True)


def crash(action, boundary, seed):
    with TemporaryDirectory() as directory:
        proc = subprocess.run([sys.executable, "-B", "-m", MODULE, "--child", directory, action, boundary],
                              cwd=paired.ROOT, timeout=30, capture_output=True,
                              env=dict(os.environ, PYTHONHASHSEED=str(seed)))
        require(proc.returncode == EXITS[boundary] and not proc.stderr and not proc.stdout,
                f"unexpected {action}/{boundary} exit {proc.returncode}")
        return recover(Path(directory), action, boundary)


def panel(smoke):
    if smoke:
        return [(("left", "right"), "left", case)
                for case in ("approved", "published", "manual", "withdrawn")]
    return [(names, reader, case) for size in (2, 4, 16)
            for names in [tuple(f"member-{i}" for i in range(size))]
            for reader in (names[0], names[-1]) for case in REVISIONS]


def counts(smoke):
    return dict.fromkeys(ARMS, len(panel(smoke)))


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    cases = panel(smoke)
    trials = [(a, b) for a in PRIOR for b in EXITS] if not smoke else []
    if reverse:
        cases.reverse()
        trials.reverse()
    rows = [compare(*case, timer=timer, rotate=(seed+i) % len(ARMS), reverse=reverse)
            for i, case in enumerate(cases)]
    exits = [crash(*t, seed) for t in trials]
    if reverse:
        rows.reverse()
        exits.reverse()
    require(len(set(r["input"] for r in rows)) == len(rows), "repeated input")
    totals = {arm: sum(r[arm]["edition"] != r["steady"]["edition"] for r in rows) for arm in ARMS}
    return dict(rows=rows, exits=exits, mismatches=totals), timer.report()


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        child(Path(sys.argv[2]), *sys.argv[3:])
    else:
        paired.main(MODULE, META, OUTPUT, files, measure, counts)
