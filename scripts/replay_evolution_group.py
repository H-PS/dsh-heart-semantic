"""Ablate peer ownership, durable observation and the pre-publication reread."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.evolution_group import GroupFeedbackEvolution
from s90_lanes.feedback_watermark import provision
from scripts.calibrate_evolution_feedback import BASE, DAY, NOW, REVIEWER
from scripts.calibrate_evolution_group import journal, private, revoked, roster
from scripts.feedback_group_cases import counts as lengths
from scripts.paired_projection import REPORTS, SEEDS, Timings, digest, main, require
from scripts import replay_evolution_batches, replay_feedback_watermark

OUTPUT = REPORTS / "v3/EVOLUTION-GROUP-r71.json"
ARMS = ("private", "snapshot", "observed", "group")
FAULTS = ("stale_peer", "announced", "relabel", "expired", "collision", "in_flight")
META = dict(schema="s90.evolution.group.v1", parent="667f4e0", candidate="3cadfeb", host="NOT_RUN",
            external_calls=0, generation_calls=0, arms=list(ARMS),
            scope="synthetic private streams with fixed membership and trusted display annotations",
            primary="invalid publications per arm, exact lawful review and rollback controls")


def files():
    return [*replay_feedback_watermark.inputs(), *replay_evolution_batches.files(),
            "scripts/calibrate_evolution_group.py", "scripts/replay_evolution_group.py",
            "scripts/test_replay_evolution_group.py", "s90_lanes/evolution_group.py",
            "s90_lanes/test_evolution_group.py"]


def counts(smoke):
    return {f"{n}:{arm}": (2 if smoke else 10)
            for n in ((2,) if smoke else (2, 4, 16)) for arm in ARMS}


@contextmanager
def setup(arm, names, reader):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "group.db"
        options = roster(names)
        creation = provision(path, **options)

        def open_book(audience):
            return GroupFeedbackEvolution(path, creation, **options, audience=audience,
                                          reviewer=REVIEWER, initial_traits=BASE["initial_traits"])

        book = private(reader) if arm == "private" else open_book(reader)
        yield book, open_book(names[-1] if reader == names[0] else names[0])


def invoke(arm, book, name, rows, command=None):
    if arm == "group":
        return book.project(rows, through=lengths(rows), now_utc=NOW, command=command)
    if arm == "observed":
        rows, _ = book._observe(rows, lengths(rows), NOW)
    if arm != "private":
        book._validate(rows, NOW)
        book = book._book
    return book.project(rows[name], through=len(rows[name]), now_utc=NOW, command=command)


def selection(initial):
    require(len(initial["pending"]) == 1, "missing candidate")
    fields = dict(reviewer=REVIEWER, proposal=initial["pending"][0]["id"])
    if "review_session" in initial:
        fields["review_session"] = initial["review_session"]
    return fields


def trajectory(arm, book, name, rows, retract=None):
    initial = invoke(arm, book, name, rows)
    selected = selection(initial)
    review = dict(selected, action="review", decision="approve")
    publish = dict(selected, action="publish")
    states = [initial, invoke(arm, book, name, rows, review), invoke(arm, book, name, rows, publish)]
    if retract is not None:
        states.append(invoke(arm, book, name, retract))
    return [{k: v for k, v in state.items() if k not in ("schema", "review_session")}
            for state in states]


def controls(names, reader, timings, seed, smoke, reverse):
    rows = journal(names)
    newer = revoked(rows, reader)
    fingerprint = digest([rows, newer])
    first = None
    for iteration in range(1 if smoke else 5):
        backwards = (SEEDS.index(seed) + iteration + reverse) % 2
        for arm in ARMS[::-1] if backwards else ARMS:
            with setup(arm, names, reader) as (book, _):
                trace = timings.measure(f"{len(names)}:{arm}",
                                        lambda: trajectory(arm, book, reader, rows, newer))
                require(digest([rows, newer]) == fingerprint, "changed journal")
                revisions = [v["current"]["revision"] for v in trace]
                require(revisions == [1, 1, 2, 3] and trace[-1]["current"]["rollback_of"] == "edition-2",
                        "invalid legal trajectory")
                if first is None:
                    first = digest(trace)
                require(first == digest(trace), "legal trajectory drift")
    return dict(size=len(names), reader=reader, input_sha256=fingerprint,
                trajectory_sha256=first, revisions=revisions)


def race(arm, book, peer, name, rows, newer):
    view = invoke(arm, book, name, rows)
    cmd = selection(view)
    invoke(arm, book, name, rows, dict(cmd, action="review", decision="approve"))
    # Insert the same independent commit during the publication call. The
    # private arm has no group validation, so use its own prefix read.
    target, method = (book._prefix, "read") if arm == "private" else (book, "_validate")
    original = getattr(target, method)
    advances = []

    def interrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        changed = peer.project(newer, through=lengths(newer), now_utc=NOW)
        require(not changed["pending"], "peer did not retire approval")
        advances.append(1)
        return result

    with patch.object(target, method, interrupt):
        try:
            view = invoke(arm, book, name, rows, dict(cmd, action="publish"))
        except ContractError as exc:
            require(str(exc) == "superseded review group", "unrelated rejection in race")
            view = None
    require(advances == [1], "missing peer advancement")
    current = invoke(arm, book, name, newer)
    revision = current["current"]["revision"]
    require(revision == (1 if view is None else 2), "hidden publication in_flight")
    return revision == 2


def trial(arm, names, reader, fault):
    rows = journal(names)
    other = names[-1] if reader == names[0] else names[0]
    newer = revoked(rows, other)
    with setup(arm, names, reader) as (book, peer):
        if fault == "in_flight":
            return race(arm, book, peer, reader, rows, newer)
        if fault == "collision":
            rows[other][4]["evidence"] = rows[reader][4]["evidence"]
        elif fault == "announced":
            try:
                peer.project(rows, through=lengths(newer), now_utc=NOW)
            except ContractError as exc:
                require(str(exc) == "incomplete or stale review group", "unexpected announcement error")
            else:
                raise ValueError("partial delivery accepted")
        else:
            initial = newer if fault == "stale_peer" else rows
            stamp = 30*DAY if fault == "expired" else NOW
            peer.project(initial, through=lengths(initial), now_utc=stamp)
            if fault == "relabel":
                rows[reader][4]["occasion"] = "elsewhere"
        try:
            states = trajectory(arm, book, reader, rows)
        except ContractError as exc:
            expected = ("conflicting group ownership" if fault == "collision"
                        else "incomplete or stale review group")
            require(str(exc) == expected, "unrelated refusal: " + fault)
            return False
        require(states[-1]["current"]["revision"] == 2, "missing publication")
        return True


def measure(seed, smoke, reverse):
    timings = Timings()
    cases = []
    published = dict.fromkeys(ARMS, 0)
    for size in ((2,) if smoke else (2, 4, 16)):
        names = tuple(f"reader-{i:02}" for i in range(size))
        for reader in (names[0], names[-1]):
            case = controls(names, reader, timings, seed, smoke, reverse)
            released = {arm: [] for arm in ARMS}
            for fault in FAULTS:
                for arm in ARMS[::-1] if reverse else ARMS:
                    if trial(arm, names, reader, fault):
                        released[arm].append(fault)
                        published[arm] += 1
                        require(arm != "group", "invalid publication: " + fault)
            cases.append(dict(case, released=released))
    return dict(controls=len(cases)*(1 if smoke else 5), attempts_per_arm=len(cases)*len(FAULTS),
                published=published, cases=cases), timings.report()


if __name__ == "__main__":
    main("scripts.replay_evolution_group", META, OUTPUT, files, measure, counts)
