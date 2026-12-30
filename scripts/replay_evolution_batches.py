"""Boundary study of a dense reply stream and the per-proposal batch ceiling."""
from hashlib import sha256
from itertools import product
import json
from unittest.mock import patch

from s90_integrated.schema import ContractError
from s90_lanes.indexed_evolution import IndexedFeedbackEvolution
from s90_lanes.evolution_batches import BatchedFeedbackEvolution
from s90_lanes.test_evolution_batches import STAMP, history
from scripts import replay_indexed_evolution as indexed
from scripts.paired_projection import REPORTS, SEEDS, Timings, digest, main, require

parent = indexed.parent
OUTPUT = REPORTS/"v3/EVOLUTION-BATCH-r56.json"
META = dict(schema="s90.evolution.batch.v1", parent="f7c22f1", candidate="22a2c64", host="NOT_RUN",
            external_calls=0, generation_calls=0, scope="synthetic private comments on two displays",
            primary="one complete eligible nomination at 65 to 123 claims and exact withdrawal")
ARMS = {"index": IndexedFeedbackEvolution, "batch": BatchedFeedbackEvolution}


def files():
    return [*indexed.files(), "scripts/replay_evolution_batches.py",
            "scripts/test_replay_evolution_batches.py", "s90_lanes/evolution_batches.py",
            "s90_lanes/test_evolution_batches.py"]


def cases(smoke):
    return product((64, 65) if smoke else (2, 64, 65, 122, 123), (False, True))


def counts(smoke):
    return {f"{n}:{int(late)}:{name}": 1 if smoke else 12 for n, late in cases(smoke) for name in ARMS}


def identities(rows):
    # All source messages in this panel reply directly to a displayed root.
    result = []
    for r in rows:
        if r["action"] != "feedback":
            continue
        source = rows[r["source"]-1]
        root = rows[source["reply"]-1]
        label = rows[r["display"]-1]
        require("reply" not in root and root["seq"] == label["target"], "input tree drift")
        original = json.dumps([label, r, [source, root]], ensure_ascii=False,
                              sort_keys=True, separators=(",", ":")).encode()
        result.append("claim:"+sha256(original).hexdigest())
    return sorted(result)


def observe(book, rows):
    try:
        return parent.project(book, rows, STAMP)
    except ContractError as exc:
        return str(exc)


def verify_packet(packet, sources, nominations):
    require(packet["current"]["revision"] == 1, "automatic publication")
    if nominations:
        require(len(packet["pending"]) == 1 and packet["pending"][0]["sources"] == sources,
                "source drift")
        candidate = packet["pending"][0]
        require(candidate["evidence"] == [s.replace("claim:", "entry:") for s in sources]
                and candidate["contexts"] == ["home", "work"], "unexpected evidence")
    else:
        require(not packet["pending"], "premature nomination")
    events = [event["kind"] for event in packet["timeline"]]
    expected = ["candidate"] + ["retire", "candidate"]*(nominations-1) if nominations else []
    require(events == expected, "intermediate nomination drift")


def stepped(rows, late):
    """Observe each event, including messages before their feedback is attached."""
    book = indexed.session(BatchedFeedbackEvolution)
    trace = []
    for end, row in enumerate(rows, 1):
        prefix = rows[:end]
        packet = parent.project(book, prefix, row["at_utc"])
        sources = identities(prefix)
        count = int(end == len(rows)) if late else max(len(sources)-1, 0)
        verify_packet(packet, sources, count)
        trace.append(digest(packet))
    return parent.project(book, rows, STAMP), digest(trace)


def interrupted():
    result = {}
    for name, cls in ARMS.items():
        book = indexed.session(cls)
        rows = history(65)
        only, = parent.project(book, rows[:14])["pending"]
        cmd = dict(proposal=only["id"], reviewer=parent.REVIEWER)
        parent.project(book, rows[:14], action="review", decision="approve", **cmd)
        parent.project(book, rows[:14], action="publish", **cmd)
        first = observe(book, rows)
        rows.append(parent.record(141, "undo", claim=7, actor="owner", at_utc=STAMP))
        second = observe(book, rows)
        result[name] = [p if isinstance(p, str) else p["current"]["revision"] for p in (first, second)]
    require(result == {"index": ["invalid evidence batch", "clock regression"], "batch": [2, 3]},
            "interrupted review drift")
    return result


def negatives():
    checks = {}
    for kind in ("same", "thread", "short", "conflict", "span", "invalid", "expiry", "objection"):
        rows = history(65)
        if kind == "same":
            rows[11]["occasion"] = "home"
        elif kind == "thread":
            rows[7]["reply"] = 6
        elif kind == "short":
            # First support is now exactly one second short of the required day.
            for row in rows[7:14]:
                row["at_utc"] -= 8
        elif kind == "conflict":
            rows[11]["value"] = "direct"
        elif kind == "span":
            rows[11]["right"] = 4
        elif kind == "invalid":
            rows.append(parent.record(141, "invalidate", receipt=12, evidence="stop", at_utc=STAMP))
        elif kind == "expiry":
            rows[12]["expires_utc"] = STAMP
        else:
            rows.extend([dict(rows[5], seq=141, id="other", at_utc=STAMP),
                         dict(rows[6], seq=142, source=141, assessment="reject", at_utc=STAMP)])
        view = parent.project(indexed.session(BatchedFeedbackEvolution), rows, STAMP)
        require(not view["pending"] and view["current"]["revision"] == 1, "negative nominated")
        checks[kind] = dict(input_sha256=digest(rows), output_sha256=digest(view))
    return checks


def retire(n, late):
    rows = history(n, late)
    book = indexed.session(BatchedFeedbackEvolution)
    packet = parent.project(book, rows, STAMP)
    only, = packet["pending"]
    require(only["sources"] == identities(rows), "missing source")
    command = dict(proposal=only["id"], reviewer=parent.REVIEWER)
    parent.project(book, rows, STAMP, action="review", decision="approve", **command)
    published = parent.project(book, rows, STAMP, action="publish", **command)
    require(published["current"]["revision"] == 2, "approval lost")
    if n == 123:
        # There is no 257th position. The same complete journal must respect expiry.
        after = parent.project(book, rows, 30*parent.DAY)
    else:
        rows.append(parent.record(len(rows)+1, "undo", claim=7, actor="owner", at_utc=STAMP))
        after = parent.project(book, rows, STAMP)
    require(after["current"]["revision"] == 3 and after["current"]["rollback_of"] == "edition-2"
            and after["current"]["traits"] == parent.BASE["initial_traits"] and not after["pending"],
            "rollback missing")
    return digest([packet, published, after])


def measure(seed, smoke, reverse):
    timing, records = Timings(), []
    for n, late in cases(smoke):
        rows = history(n, late)
        require(len(rows) == 2*n+10 and len(identities(rows)) == n, "wrong density")
        original = digest(rows)
        order = list(ARMS)
        first = None
        for i in range(1 if smoke else 12):
            packets = {}
            for name in order[::-1] if (i + SEEDS.index(seed) + reverse) % 2 else order:
                book = indexed.session(ARMS[name])
                key = f"{n}:{int(late)}:{name}"
                packets[name] = timing.measure(key, lambda: observe(book, rows))
            require(digest(rows) == original, "input changed")
            if first is None:
                first = packets
            require(packets == first, "unstable dense replay")
        expected = first["batch"] if n <= 64 else "invalid evidence batch"
        require(first["index"] == expected and type(first["batch"]) is not str, "parent changed")
        nominations = 1 if late else n-1
        verify_packet(first["batch"], identities(rows), nominations)
        sequential, trace = stepped(rows, late)
        require(first["batch"] == sequential, "coalesced delivery drift")
        records.append(dict(claims=n, late=late, input_sha256=original, rows=len(rows),
                            parent_accepted=n <= 64, sources=len(sequential["pending"][0]["sources"]),
                            prefixes=len(rows), prefix_sha256=trace, nominations=nominations,
                            rollback="expiry" if n == 123 else "undo",
                            trace_sha256=retire(n, late)))
    with patch.dict(indexed.ARMS, index=BatchedFeedbackEvolution):
        approvals = indexed.approvals(reverse)
        controls = []
        for _, rows, expected in parent.controls(smoke):
            packet, _, token = indexed.compare(lambda cls: parent.project(indexed.session(cls), rows), reverse)
            require(len(packet["pending"]) == int(expected), "control drift")
            controls.append(token)
    return dict(dense=records, approval_sha256=digest(approvals), decisions=len(approvals),
                interrupted=interrupted(), negatives=negatives(),
                control_sha256=digest(controls), controls=len(controls)), timing.report()


if __name__ == "__main__":
    main("scripts.replay_evolution_batches", META, OUTPUT, files, measure, counts)
