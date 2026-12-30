"""Bind the optional one-hop experiment to the exported v1 pool and selected frames."""
from collections import Counter

from s90_integrated.schema import ContractError
from . import link, transfer57 as transfer


def summary(arm, pool, events):
    """Closed metadata only. Never put the original spans or utterances in shadow logs."""
    added = {transfer._key(a) for a in pool if transfer._SLOT in a["evidence"]}
    selected = {(tuple(e["predicate"]), a["role"], tuple(a["span"]))
                for e in events for a in e["arguments"]}
    places = {transfer._key(a) for a in pool if transfer._LOCATION in a["evidence"]}
    return dict(status="RUN", policy=arm, model_sha256=transfer.MODEL_SHA256,
                proposed=len(added), emitted=len(added & selected), derived=len(places),
                derived_emitted=len(places & selected),
                downgraded=sum(e["attribution"]["reason"] == "history_without_independent_assertion"
                               for e in events))


def verify(result, turns, candidates, arm):
    """Check geometry, one-hop origins and exact shared-object identity after decoding."""
    pool, events = result["argument_candidates"], result["events"]
    info = result["diagnostics"].get("history_transfer")
    expected = summary(arm, pool, events)
    if (type(info) is not dict or info != expected
            or any(type(info[k]) is not type(value) for k, value in expected.items())):
        raise ContractError("invalid history transfer diagnostics")
    raw = [row["text"].encode("utf-16-le") for row in turns]
    index = {tuple(c["span"]): c for c in candidates}
    base = [a for a in pool if transfer._SLOT not in a["evidence"]]
    pairs = transfer._pairs(raw, index, base) if arm == "postposition" else {}
    bank = transfer._sources(index, base, pairs)
    origins = {(role, span) for items in bank.values() for _, role, span in items}
    stems = transfer._model()["stems"] if pairs else ()
    by_key, slots, counts = {}, set(), Counter()
    for item in pool:
        key = p, role, s = transfer._key(item)
        counts[p, role] += 1
        if (p not in index or key in by_key or counts[p, role] > link._LIMIT
                or s[0] > p[0]):
            raise ContractError("invalid history pool")
        by_key[key] = item
        evidence = item["evidence"]
        if transfer._SLOT not in evidence:
            if any(tag in evidence for tag in (transfer._LOCAL, transfer._LOCATION, transfer._SHARED)):
                raise ContractError("missing history slot")
            continue
        slot = p, link._SLOTS[role]
        if (slot in slots or not 0 < p[0] - s[0] <= link._WINDOW or (role, s) not in origins
                or evidence[:3] != [transfer._LOCAL, link._MARKER, transfer._SLOT]):
            raise ContractError("invalid history origin")
        slots.add(slot)
        pair = pairs.get(s[0])
        derived = role == "location" and pair and pair[0][0] == s
        if not derived:
            if len(evidence) != 3:
                raise ContractError("unexpected history evidence")
            continue
        suffix = [transfer._LOCATION]
        if transfer._SHARED in evidence:
            supported = transfer._text(raw, p) in stems
            suffix += [transfer._SHARED, "origin56:locative-complement" if supported else "origin56:unsupported"]
            if p[0] != s[0] + 1 or (item["confidence"] > 0) != supported:
                raise ContractError("invalid location transfer")
        elif item["confidence"] != 0:
            raise ContractError("unbound location score")
        if evidence[3:] != suffix:
            raise ContractError("invalid location evidence")

    chosen = set()
    for event in events:
        p = tuple(event["predicate"])
        for arg in event["arguments"]:
            s = tuple(arg["span"])
            key = p, arg["role"], s
            item = by_key.get(key)
            if (not item or key in chosen or item["confidence"] <= .5
                    or item["confidence"] != arg["confidence"]
                    or (p[0] != s[0] and event["memory_eligible"])):
                raise ContractError("unverified selected role")
            chosen.add(key)
            if transfer._LOCATION in item["evidence"]:
                obj = pairs[s[0]][0][1]
                if not any(a["role"] == "theme" and tuple(a["span"]) == obj for a in event["arguments"]):
                    raise ContractError("transferred place lost its shared object")
    if Counter(transfer._key(a) for a in result["triples"]) != Counter(chosen):
        raise ContractError("inconsistent history triples")
