"""Measure the cost of rejecting shared roots when copying direction is unobserved."""
import argparse
from itertools import product
import json
import re

from s90_integrated.schema import ContractError
from s90_lanes.self_history import SelfHistory
from s90_lanes.self_origin import OriginHistory
from scripts.export_s90_matrix import publish_json
from scripts import replay_self_origin as replay
from scripts.replay_self_history import BINDING, chain, digest, encoded, event, git, require

OUT = replay.OUT.with_name("SELF-ORIGIN-direction-r67.json")
PAIRED = ("note_copied", "proof_copied")
CONTROLS = ("independent", "proof_withdrawn", "return_copied")


def fixture(kind, proof_first, withdraw_note, case):
    rows = chain()
    proof = rows.pop()
    note = event(5, kind, evidence="note", claim="completed")
    for item in ((proof, note) if proof_first else (note, proof)):
        item.update(seq=len(rows) + 1, at_utc=5)
        rows.append(item)
    if withdraw_note:
        rows.append(event(len(rows) + 1, "withdraw", source=note["seq"]))
    if case == "proof_withdrawn":
        rows.append(event(len(rows) + 1, "withdraw", source=proof["seq"]))
    roots = {}
    if case in PAIRED:
        roots = {"note": ("shared",), "effect1": ("shared",)}
    elif case == "return_copied":
        roots = {"effect1": ("return1",)}
    return dict(pages=[rows[:5], rows[5:]], now=rows[-1]["at_utc"], roots=roots)


def replay_visible(history):
    pages = history["pages"]
    raw, first, last = replay.prepare(history)
    inputs = dict(generations=pages, through=list(map(len, pages)), now_utc=history["now"])
    visible = encoded([BINDING, inputs, digest(raw), first, last])
    parent = SelfHistory(**BINDING).project(**inputs, checkpoint=raw,
                                            latest=iter((first.digest, last.digest)).__next__)
    try:
        strict = OriginHistory(**BINDING).project(**inputs, checkpoint=raw,
                                                  latest=iter((first, last)).__next__)
    except ContractError as exc:
        if str(exc) != "verification shares an observation root":
            raise
        strict = None
    else:
        require(strict == parent, "accepted view changed")

    # Counterfactual only. This panel has exactly one proof. Ignore references
    # appended after it and score the resulting releases without returning a view.
    roots = dict(first.observations)
    earlier = set()
    for page in pages:
        for row in page:
            if "evidence" not in row:
                continue
            lineage = roots[row["evidence"]]
            if row["kind"] == "verify":
                present = bool(parent["experiences"])
                return dict(visible=digest(visible), claims=len(parent["unverified"]),
                            strict_refused=strict is None,
                            released=dict(parent=present, strict=strict is not None and present,
                                          sequence=present and earlier.isdisjoint(lineage)))
            earlier.update(lineage)
    raise ValueError("missing verification")


def measure():
    rows = []
    for kind, first, withdrawn in product(("plugin_report", "inference"), (False, True), (False, True)):
        pair = []
        for case in PAIRED + CONTROLS:
            result = replay_visible(fixture(kind, first, withdrawn, case))
            if case in PAIRED:
                pair.append(result)
            rows.append(dict(kind=kind, proof_first=first, withdraw_note=withdrawn, case=case,
                             expected=case in ("independent", "note_copied"), **result))
        require(pair[0] == pair[1], "copy direction leaked into visible evidence")
    paired = [row for row in rows if row["case"] in PAIRED]
    errors = {}
    for arm in ("parent", "strict", "sequence"):
        errors[arm] = dict(
            false_release=sum(r["released"][arm] and not r["expected"] for r in paired),
            false_refusal=sum(not r["released"][arm] and r["expected"] for r in paired))
    return dict(rows=rows, paired_errors=errors)


def sources():
    paths = ("scripts/audit_self_origin_direction.py", "scripts/test_audit_self_origin_direction.py")
    return replay.sources() | {p: digest((replay.ROOT / p).read_bytes()) for p in paths}


def document(commit, files):
    return dict(schema="s90.self.direction.v1", source_commit=commit, sources=files,
                inputs="synthetic hidden direction, no authoritative dependency edges",
                host="NOT_RUN", generation_calls=0, external_effects=0,
                parent="SelfHistory", strict="OriginHistory", sequence="counterfactual only",
                **measure())


def verify(raw, files):
    commit = json.loads(raw)["source_commit"]
    require(type(commit) is str and re.fullmatch("[0-9a-f]{40}", commit), "bad revision")
    require(encoded(document(commit, files)) == raw, "direction drift")
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    head, files = git("rev-parse", "HEAD"), sources()
    require(not git("status", "--short", "--", *files), "commit inputs first")
    raw = encoded(document(head, files)) if args.write else OUT.read_bytes()
    revision = verify(raw, files)
    require(not git("diff", "--name-only", revision, "--", *files), "source drift")
    require(head == git("rev-parse", "HEAD") and files == sources(), "late input drift")
    if args.write:
        publish_json(OUT, raw, create_only=True)
    require(OUT.read_bytes() == raw, "archive drift")
    doc = json.loads(raw)
    print(OUT.name, len(doc["rows"]), doc["paired_errors"])


if __name__ == "__main__":
    main()
