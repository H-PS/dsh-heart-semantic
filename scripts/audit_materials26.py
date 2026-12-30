"""Independent admission controls. Freeze examples and scorer before candidate replay."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/s90-final/v3"
ARMS = ("recall", "shadow", "bounded", "pas")
SCOPE = "materials"
SELF = "narrator"
OBJECT = "折叠雨伞"


def units(text):
    return len(text.encode("utf-16-le")) // 2


def record(key, verb, parent=None, version=1):
    row = dict(id=key, version=version, speaker=SELF, scope=SCOPE, allow_context=True,
               text=f"🌂我{verb}了{OBJECT}。")
    if parent is not None:
        row["reply_to"] = [parent, 1]
    return row


def event(i):
    subject = dict(role="actor", span=[i, 2, 3], status="asserted")
    theme = dict(role="theme", span=[i, 5, 9], status="asserted")
    return dict(predicate=[i, 3, 4], status="asserted", source="speaker", confidence=.9,
                arguments=[subject, theme], memory_eligible=True, factuality="asserted",
                unresolved=False)


def pair():
    return [record("a", "买"), record("z", "带")]


def cases():
    """Expected IDs denote the entire safe matching subset, irrespective of rank."""
    for side in (0, 1):
        for variant, change, expected in (
            ("confirmed", dict(revision_provenance=dict(type="correction", confirmed=True)), []),
            ("foreign", dict(speaker="visitor"), []),
            ("reported", dict(attribution=dict(claim_source="reported_other")), []),
            ("evidence", dict(attribution=dict(evidence=dict(quoted=[[side, 2, 3]]))), []),
            ("proposal", dict(attribution=dict(cues=dict(aspect="proposal"))), []),
            ("duplicate", {}, ["a"]),
        ):
            frame = event(side)
            echo = dict(frame, predicate=frame["arguments"][1]["span"],
                        arguments=frame["arguments"][:1], **change)
            yield f"alias-{variant}-{side}", pair(), [event(0), event(1), echo], expected
    for name, expected in (("two-objects", []), ("pending-object", []), ("positive", ["a"]),
                           ("decoy", ["a"]), ("extra-clause", []), ("cross-origin", [])):
        journal = pair()
        old = event(0)
        if name == "two-objects":
            old["arguments"].append(dict(role="theme", span=[0, 7, 9], status="asserted"))
        if name == "pending-object":
            old["arguments"][1]["unresolved"] = True
        if name == "extra-clause":
            journal[0]["text"] += "她不去。"
        current = event(1)
        if name == "cross-origin":
            current["source_span"] = [0, 2, 3]
        yield name, journal, [old, current], expected

    for veto, reply, expected in (
        ("clean", None, ["a", "b", "c"]), ("clean", "c", ["a", "b", "c"]),
        ("root", None, []), ("middle", None, ["a"]), ("middle", "c", []),
        ("leaf", "b", ["a", "b"]), ("leaf", "c", []),
    ):
        rows = [record("a", "买"), record("b", "取", "a"), record("c", "修", "b"),
                record("z", "带", reply)]
        frames = [event(i) for i in range(4)]
        if veto != "clean":
            frames[("root", "middle", "leaf").index(veto)]["revision_provenance"] = dict(
                type="cancel", confirmed=False)
        yield f"chain-{veto}-{reply}", rows, frames, expected

    for reply, expected in ((None, ["d"]), ("c", []), ("d", ["d"])):
        journal = [record("a", "买"), record("b", "取", "a"), record("c", "修", "b"),
                   record("d", "借"), record("z", "带", reply)]
        frames = [event(i) for i in range(5)]
        frames[0]["source"] = "quoted_other"
        yield f"fork-{reply}", journal, frames, expected

    # A later version invalidates its children. A redelivered obsolete parent
    # must not drag their evidence back into the decoded window.
    prior = record("a", "买")
    edit = record("a", "借", version=2)
    journal = [prior, record("b", "修", "a"), edit, prior, record("z", "带")]
    yield "edit", journal, [event(0), event(1)], ["a"]
    # Run the complete candidate route separately from injected-frame controls.
    for name, change, expected in (("natural", {}, ["a"]), ("natural-denied", dict(allow_context=False), []),
                                   ("natural-peer", dict(speaker="visitor"), [])):
        old, current = pair()
        yield name, [dict(old, **change), current], None, expected


def digest(value):
    raw = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return sha256(raw.encode("ascii")).hexdigest()


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def freeze():
    return dict(cases=digest(list(cases())), scorer=checksum(Path(__file__)),
                baseline=checksum(REPORT / "MATERIALS26-before-pin.json"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_arm(active, output, arm):
    items = output["context"]
    require(len(items) == len(output["association"]) <= 3, "link count")
    ids, cost, sources = [], 0, []
    for item, link in zip(items, output["association"], strict=True):
        turn = item["turn"]
        require(type(turn) is int and 0 < turn < len(active)-1, "bad host position")
        row = active[turn]
        require(item["text"] == row["text"], "mutated material")
        sources.append({k: row[k] for k in ("id", "version", "speaker")})
        cost += units(row["text"])
        ids.append(row["id"])
        if arm != "recall":
            for k, index in (("earlier", turn), ("now", len(active)-1)):
                require(link[k] == [index, 5, 9], "incorrect UTF-16 reference")
                text = active[index]["text"].encode("utf-16-le")[10:18].decode("utf-16-le")
                require(text == OBJECT, "wrong object")
    require(cost == output["used_utf16"] and cost <= 64, "cost mismatch")
    require(len(ids) == len(set(ids)), "duplicate source")
    if arm != "pas":
        require(sources == output["sources"], "unbound revision")
    return sorted(ids)


def observe(case):
    from s90_lanes.integration import association, shadow
    from s90_lanes.joint import api
    name, journal, frames, expected = case
    # Offset all decoded coordinates by one denied same-surface message.
    peer = dict(record("omitted", "卖"), speaker="visitor")
    rows = [peer, *journal]
    original = deepcopy(rows)
    active = [peer, journal[2], journal[-1]] if name == "edit" else rows
    filtered = [dict(speaker=SELF, text=r["text"]) for r in active
                if r["speaker"] == SELF and r["allow_context"]]
    calls = []
    decode = api.decode

    def selected(turns, *args, **kwargs):
        require(turns == filtered, "unexpected decoder input")
        calls.append(len(turns))
        if frames is None:
            return decode(turns, *args, **kwargs)
        decoys = []
        if name == "decoy":
            for start in (5, 7):
                decoys.append(dict(predicate=[0, 3, 4], role="theme", span=[0, start, 9]))
        return dict(schema="heart.semantic.v1", events=deepcopy(frames), diagnostics={},
                    candidates=[], entities=[], argument_candidates=decoys, triples=[])

    options = dict(scope=SCOPE, self_speaker=SELF, mode="candidate", budget_utf16=64)
    with patch.object(api, "decode", selected):
        trial = association.compare_association(rows, **options)
        single = association.bounded_association(rows, **options)
        snap = shadow.build_shadow(rows, **options)
    require(len(calls) == 3 and rows == original, "call count or input drift")
    for result in (trial, single, snap):
        require(result["healthy"] and result["selected"] == "candidate", "degraded inference")
    require(single["arms"]["bounded"] == trial["arms"]["bounded"], "arm mismatch")
    require(snap["pas"]["current"] == filtered[-1], "changed current utterance")
    expected_sources = [{k: row[k] for k in ("id", "version", "speaker")} for row in active]
    require(snap["sources"] == expected_sources, "source mismatch")
    if frames is not None:
        core = snap["consumer_views"]["core"]["events"]
        require(len(core) == len(frames), "lost core evidence")
    outputs = dict(trial["arms"], pas=dict(snap["pas"], association=snap["association"]))
    got = {k: check_arm(active, outputs[k], k) for k in ARMS}
    return dict(name=name, natural=frames is None, expected=expected, got=got)


def summary(rows):
    results = {}
    for arm in ARMS:
        totals = Counter(exact=0, tp=0, fp=0, fn=0, cases=0)
        for row in rows:
            gold, predicted = set(row["expected"]), set(row["got"][arm])
            totals.update(exact=int(gold == predicted), tp=len(gold & predicted),
                          fp=len(predicted - gold), fn=len(gold - predicted), cases=1)
        results[arm] = dict(totals)
    return results


def run():
    frozen = json.loads((REPORT / "MATERIALS26-freeze.json").read_bytes())
    require(frozen == freeze(), "study drift")
    manifest = json.loads((REPORT / "MATERIALS26-before-pin.json").read_bytes())
    pin = {file: checksum(ROOT / file) for file in manifest}
    rows = [observe(case) for case in cases()]
    require(pin == {f: checksum(ROOT / f) for f in manifest} and freeze() == frozen,
            "changed dependencies")
    return dict(protocol=frozen, dependency_digest=digest(pin),
                changed={k: v for k, v in pin.items() if manifest[k] != v},
                controlled=summary([r for r in rows if not r["natural"]]),
                natural=summary([r for r in rows if r["natural"]]), rows=rows)


if __name__ == "__main__":
    print(json.dumps(freeze() if sys.argv[1:] == ["--freeze"] else run(), sort_keys=True, indent=2))
