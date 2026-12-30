"""Compare equal-length private review histories, with and without resident state."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import paired_projection as paired, replay_review_journal as parent
from scripts.calibrate_evolution_feedback import DAY, NOW
from scripts.calibrate_evolution_group import journal, revoked
from scripts.paired_projection import digest, require
from scripts.replay_evolution_group import selection
from s90_integrated.schema import ContractError
from s90_lanes.review_journal import JournaledReview, ResidentReview


MODULE = "scripts.replay_resident_review"
OUTPUT = paired.REPORTS / "v3/REVIEW-JOURNAL-r85.json"
META = dict(parent="599c245e8845", mechanism="REVIEW-JOURNAL", host="NOT_RUN",
            primary="CPU p95 <= 0.50 times full replay for an unchanged read at 64 events",
            scope="local synthetic feedback and trusted redelivery, explicit commands",
            timing="complete reopen trajectories excluding provisioning, depth reads excluding setup",
            external_calls=0, generation_calls=0)
DEPTHS = (3, 8, 16, 64)
SAMPLES = 24
READERS = dict(journal=JournaledReview, resident=ResidentReview)
ARMS = ("fresh", *READERS)


def files():
    return [*parent.files(), "s90_lanes/test_resident_review.py",
            "scripts/replay_resident_review.py", "scripts/test_replay_resident_review.py"]


def _open(cls, root, data, floor):
    return cls(root / "editions", data["key"], root / "progress", data["creation"],
               floor=floor, **data["binding"])


def _fingerprint(state):
    # Session and receipt values contain per-database randomness. Compare
    # every projected field and separately check the actual receipt on retry.
    public = {k: v for k, v in state.items() if k not in ("review_session", "receipt")}
    return [digest(public), int(state.get("receipt", "0").partition(":")[0])]


def _flow(root, data, arm, rows, latest, now, case):
    cls = READERS.get(arm)
    book = _open(cls, root, data, data["floor"]) if cls else parent._fresh(root, data)
    trace = []

    def read(records, command=None, at=NOW):
        state = parent._read(book, records, command, at)
        trace.append(_fingerprint(state))
        return state

    choice = selection(read(rows))
    decision = "reject" if case == "rejected" else "approve"
    state = read(rows, dict(choice, action="review", decision=decision))
    publish = dict(choice, action="publish")
    if case not in ("approved", "rejected"):
        state = read(rows, publish)
    if case == "manual":
        state = read(rows, parent._rollback(state))
    book = _open(cls, root, data, state["receipt"]) if cls else parent._fresh(root, data)
    result = read(latest, at=now)
    require(state["review_session"] != result["review_session"], "reused writer")
    cmd = dict(publish, review_session=result["review_session"])
    require(parent._blocked(book, latest, cmd, now), "unexpected publication")
    require(read(latest, at=now) == result, "retry changed view or receipt")
    current = result["current"]
    return dict(edition=digest(current), revision=current["revision"], reason=current.get("reason"),
                pending=len(result["pending"]), blocked=True), trace


def validate(row):
    require(row["resident"] == row["journal"], "restored edition or review state changed")
    require(row["traces"]["resident"] == row["traces"]["journal"], "intermediate review drift")
    case = row["case"]
    events = 2 if case in ("approved", "rejected") else 4 if case == "manual" else 3
    last = events + int(case in ("peer", "expired", "withdrawn"))
    trace = row["traces"]["journal"]
    require([step[1] for step in trace] == [*range(1, events+1), last, last]
            and trace[-1] == trace[-2], "trace shape")
    reason = {"manual": "manual", "withdrawn": "support_retired", "expired": "support_retired"}
    require(row["journal"]["revision"] == parent.REVISIONS[case]
            and row["journal"]["reason"] == reason.get(case)
            and row["fresh"]["reason"] is None
            and row["fresh"]["pending"] == int(case not in ("withdrawn", "expired"))
            and row["journal"]["pending"] == int(row["case"] == "approved")
            and row["fresh"]["revision"] == 1, "wrong control or recovery")
    require(all(row[a]["blocked"] is True for a in ARMS), "unreviewed publication")


def compare(names, reader, case, timer, rotate, reverse):
    rows = journal(names)
    peer = names[-1] if reader == names[0] else names[0]
    latest = revoked(rows, reader if case == "withdrawn" else peer) if case in ("withdrawn", "peer") else rows
    now = 30*DAY if case == "expired" else NOW
    row = dict(size=len(names), reader=reader, case=case, traces={},
               input=digest([reader, rows, latest, now, case]))
    arms = ARMS[rotate:] + ARMS[:rotate]
    for arm in reversed(arms) if reverse else arms:
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = parent._setup(root, names, reader, arm in READERS)
            def operation():
                return _flow(root, data, arm, rows, latest, now, case)
            row[arm], trace = timer.measure(arm, operation)
            if arm in READERS:
                row["traces"][arm] = trace
    validate(row)
    return row


def _published(root, cls, rows):
    data = parent._setup(root, tuple(rows), "left", True)
    book = _open(cls, root, data, data["floor"])
    choice = selection(parent._read(book, rows))
    parent._read(book, rows, dict(choice, action="review", decision="approve"))
    state = parent._read(book, rows, dict(choice, action="publish"))
    require(state["current"]["revision"] == 2, "expected publication")
    return book, state, data


def depth(timer, depths, samples, swap):
    """Advance both ledgers together. Drop memory only on the ablation arm."""
    rows = journal()
    names = ("journal", "resident", "discard")
    trace = {}
    with TemporaryDirectory() as tmp:
        books, previous, bindings, roots = {}, {}, {}, {}
        for name in names:
            roots[name] = Path(tmp) / name
            roots[name].mkdir()
            cls = ResidentReview if name == "discard" else READERS[name]
            books[name], previous[name], bindings[name] = _published(roots[name], cls, rows)
        for n in range(3, max(depths)+1):
            now = NOW + n - 3
            if n > 3:
                for name in names:
                    previous[name] = parent._read(books[name], rows, now=now)
            reference = _fingerprint(previous["journal"])
            require(reference[1] == n and all(_fingerprint(state) == reference
                                             for state in previous.values()), "history depth drift")
            if n not in depths:
                continue
            trace[str(n)] = reference
            for i in range(samples):
                arms = names[i % 3:] + names[:i % 3]
                for name in reversed(arms) if swap else arms:
                    if name == "discard":
                        books[name]._resident = None
                    def read():
                        return parent._read(books[name], rows, now=now)
                    current = timer.measure(f"{name}-{n}", read)
                    require(current == previous[name], "same-cut reread changed")
        # A warm state must also be reconstructible after memory is lost.
        for name in names:
            cls = ResidentReview if name == "discard" else READERS[name]
            fresh = _open(cls, roots[name], bindings[name], previous[name]["receipt"])
            reopened = parent._read(fresh, rows, now=now)
            require(reopened["receipt"] == previous[name]["receipt"]
                    and _fingerprint(reopened) == reference, "depth reopen drift")
    return trace


def fork_trial(cls):
    """Standalone Linux replay only. Child exits without disposing parent resources."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        rows = journal()
        data = parent._setup(root, tuple(rows), "left", True)
        book = _open(cls, root, data, data["floor"])
        choice = selection(parent._read(book, rows))
        approved = parent._read(book, rows, dict(choice, action="review", decision="approve"))
        pid = os.fork()
        if pid == 0:
            try:
                parent._read(book, rows, dict(choice, action="publish"))
            except ContractError as exc:
                os._exit(85 if str(exc) == "reopen review in this process" else 86)
            except BaseException:
                os._exit(87)
            os._exit(0)
        status = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
        restored = parent._read(_open(cls, root, data, approved["receipt"]), rows)
        require(status == 85 and restored["current"]["revision"] == 1
                and restored["receipt"] == approved["receipt"] and len(restored["pending"]) == 1,
                "inherited approval or changed journal")
        return dict(exit=status, revision=restored["current"]["revision"],
                    pending=len(restored["pending"]), same_receipt=True)


def counts(smoke):
    sizes = dict.fromkeys(ARMS, len(parent.panel(smoke)))
    sizes.update({f"{a}-{n}": 3 if smoke else SAMPLES for a in (*READERS, "discard")
                  for n in (DEPTHS[:2] if smoke else DEPTHS)})
    return sizes


def measure(seed, smoke, reverse):
    timer = paired.Timings()
    panel = parent.panel(smoke)
    if reverse:
        panel.reverse()
    rows = [compare(*args, timer, (seed+i) % len(ARMS), reverse)
            for i, args in enumerate(panel)]
    if reverse:
        rows.reverse()
    require(len({r["input"] for r in rows}) == len(rows), "duplicate trajectory")
    trace = depth(timer, DEPTHS[:2] if smoke else DEPTHS, 3 if smoke else SAMPLES,
                  (seed == 23) != reverse)
    forks = {name: fork_trial(cls) for name, cls in READERS.items()} if not smoke else {}
    return dict(rows=rows, depth=trace, forks=forks), timer.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, counts)
