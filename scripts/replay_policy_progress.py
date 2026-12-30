"""Offline rollback panel. The two partial comparisons exist only in this experiment."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import paired_projection as paired
from scripts import replay_shared_policy as parent
from scripts.paired_projection import require
from s90_lanes.capability import api, shared_policy
from s90_lanes.capability.quarantine import RecoveryError
from s90_lanes.capability.shared_policy import PolicyStore

MODULE = "scripts.replay_policy_progress"
OUTPUT = paired.REPORTS / "v3/POLICY-PROGRESS-r91.json"
META = dict(parent="94e789f5bcf3", mechanism="POLICY-PROGRESS", host="NOT_RUN",
            scope="offline mock, restore one closed file, trusted separate progress",
            primary="no extra attempts after rollback of consumption or release",
            timing="prior and full only, grant through duplicate receipt, exclude setup",
            generation_calls=0, external_calls=0)
ARMS = ("prior", "release", "usage", "full")
SPENT = ("spent", "unknown", "rejoin")
CHANGED = ("stop", "resume", "cut")
CONTROLS = ("clean", "spare", "other", "intact", "disabled")
LIMIT = "dual"


def files():
    return [*parent.files(), "s90_lanes/capability/test_policy_progress.py",
            "scripts/replay_policy_progress.py", "scripts/test_replay_policy_progress.py"]


def create(root, arm):
    progress = None if arm == "prior" else root / "progress"
    return PolicyStore.provision(root / "main", progress=progress)


def projection(rows, arm):
    return {key: row[:2] if arm == "release" else row[2] for key, row in rows.items()}


@contextmanager
def partial_check(arm, latest):
    # For the ablations only, allow a different snapshot if the one retained
    # dimension equals the witness captured under lock before the restore.
    if arm not in ("release", "usage"):
        yield
        return
    verify = shared_policy._verify_progress

    def reduced(db, stamp):
        try:
            verify(db, stamp)
        except RecoveryError as error:
            if str(error) != "policy progress mismatch":
                raise
            data, = db.execute("SELECT data FROM main.policies").fetchone()
            rows = {k: tuple(fields) for k, *fields in shared_policy._ROW.iter_unpack(data)}
            if projection(rows, arm) != latest:
                raise

    with patch.object(shared_policy, "_verify_progress", reduced):
        yield


def exercise(arm, size, index, event):
    with TemporaryDirectory() as tmp:
        store = create(Path(tmp), arm)
        limit = 2 if event == "spare" else 1

        def session(initial):
            return parent.Client("both", store, size, index, initial=initial, limit=limit)

        host, peer = session(True), session(False)
        ticket = peer.prepare("trial")
        before = store.path.read_bytes()
        marker = store.progress.read_bytes() if store.progress else None
        warm = 0
        if event in (*SPENT, "spare", "intact", LIMIT):
            mock = api._mock_call

            def interrupt(step, *args, **kwargs):
                if event == "unknown" and step is host.steps[index]:
                    raise OSError("mock interruption")
                return mock(step, *args, **kwargs)

            with patch.object(api, "_mock_call", interrupt):
                receipt = host.invoke(host.prepare("first"))
            require(receipt.status == ("unknown" if event == "unknown" else "simulated_only"),
                    "wrong warm outcome")
            warm = receipt.attempted
        if event in (*CHANGED, "disabled", "other"):
            step = host.handles[-1 if event == "other" else index]
            host.rt.configure(step, revision=2, audience=(parent.OWNER,) if event == "cut" else (),
                              limit=0 if event == "cut" else 1)
            if event == "resume":
                host.rt.configure(step, revision=3, audience=(parent.OWNER,), limit=1)
        with store._open() as snapshot:
            latest = projection(snapshot.rows, arm)
        if event in (*SPENT, *CHANGED, LIMIT):
            require(store.path.stat().st_size == len(before), "not a same-size restore")
            store.path.write_bytes(before)
            if event == LIMIT and marker is not None:
                store.progress.write_bytes(marker)
        books = [store.path] + ([store.progress] if store.progress else [])
        original = [path.read_bytes() for path in books]
        with partial_check(arm, latest), patch.object(
                api, "_mock_call", wraps=api._mock_call) as calls:
            try:
                if event == "rejoin":
                    new = session(False)
                    ticket = new.prepare("fresh")
                    peer = new
                status = peer.invoke(ticket).status
            except (ValueError, RecoveryError) as error:
                status = str(error)
        receipt = peer.rt.inspect(parent.OWNER, ticket.ticket)
        return dict(status=status, warm=warm, attempts=receipt.attempted, receipt=receipt.status,
                    completed=len(receipt.completed),
                    calls=[c.args[0].provider for c in calls.call_args_list],
                    book_changed=any(p.read_bytes() != old for p, old in zip(books, original)))


def expected(arm, size, index, event):
    warm = (index + 1 if event == "unknown" else
            size if event in ("spent", "rejoin", "intact", "spare", LIMIT) else 0)
    status = "simulated_only"
    if event == "intact":
        status = "plan exceeds shared budget"
    elif event == "disabled":
        status = "superseded shared policy"
    elif ((arm in ("usage", "full") and event in SPENT)
          or (arm in ("release", "full") and event in CHANGED)):
        status = "policy progress mismatch"
    n = size if status == "simulated_only" else 0
    return dict(status=status, warm=warm, receipt="simulated_only" if n else "confirmed",
                attempts=n, completed=n, calls=[parent.source(i) for i in range(n)],
                book_changed=bool(n))


def cases(smoke):
    if smoke:
        return [(2, 1, e) for e in ("spent", "resume", "spare", LIMIT)]
    return [(n, i, e) for n in (1, 2, 3, 5) for i in range(n)
            for e in (*SPENT, *CHANGED, *CONTROLS, LIMIT)]


def label(case):
    return "/".join(map(str, case))


def validate(rows, smoke):
    require(set(rows) == set(ARMS), "missing progress arm")
    panel = cases(smoke)
    for arm, results in rows.items():
        require(set(results) == {label(c) for c in panel}, "progress cases")
        for case in panel:
            row = results[label(case)]
            require(paired.encode(row) == paired.encode(expected(arm, *case)),
                    f"progress drift {arm} {label(case)}")


def panel(smoke=False, reverse=False):
    order = -1 if reverse else 1
    rows = {arm: {label(c): exercise(arm, *c) for c in cases(smoke)[::order]}
            for arm in ARMS[::order]}
    validate(rows, smoke)
    return rows


def counts(smoke):
    return dict.fromkeys(("prior", "full"), 3 if smoke else 72)


def measure(seed, smoke, reverse):
    rows = panel(smoke, reverse)
    times = paired.Timings()
    rounds = counts(smoke)["prior"] // 3
    for n in (1, 3, 5):
        with TemporaryDirectory() as tmp:
            clients = {}
            for arm in counts(smoke):
                root = Path(tmp) / arm
                root.mkdir()
                clients[arm] = parent.Client("both", create(root, arm), n, n - 1, initial=True,
                                             limit=rounds, capacity=rounds)
            for i in range(rounds):
                order = -1 if (seed + i + reverse) % 2 else 1
                for arm in list(clients)[::order]:
                    client = clients[arm]
                    result = times.measure(arm, lambda: client.invoke(client.prepare(f"op_{i}")))
                    require(result.status == "simulated_only" and result.attempted == n,
                            "trace lost")
            for client in clients.values():
                require(client.reserved() == [rounds] * n, "allowance drift")
    return rows, times.report()


if __name__ == "__main__":
    paired.main(MODULE, META, OUTPUT, files, measure, counts)
