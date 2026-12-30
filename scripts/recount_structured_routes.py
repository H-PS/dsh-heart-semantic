"""Reconstruct C losses per gold role from events, independently of projected triples."""
from collections import Counter
from hashlib import sha256
import json
import sys

from s90_lanes.eval.worker import measure
from scripts import audit_structured_routes as audit
from scripts.audit_research_routes import encode, inputs, require, signature
from scripts.recount_research_routes import recount, omissions
from scripts.structured_controls import intervene

PIN = "cd91d61272cb92b3b4d87fd477e0a4b4573402fb4df5c89287f451060ae68334"


def classify(out, gold):
    proposed = {tuple(c["predicate"]) for c in out["candidates"]}
    selected = {tuple(e["predicate"]): e["arguments"] for e in out["events"]}
    offered = {(tuple(c["predicate"]), c["role"], tuple(c["span"])) for c in out["argument_candidates"]}
    stages = {}
    for p, role, span in gold:
        if p not in proposed:
            value = "no_candidate"
        elif p not in selected:
            value = "not_selected"
        elif any(a["role"] == role and tuple(a["span"]) == span for a in selected[p]):
            value = "hit"
        elif (p, role, span) in offered:
            value = "wrong_choice"
        else:
            value = "no_argument"
        stages[p, role, span] = value
    return stages, selected


def movements(rows, original, controls):
    flow, history = Counter(), Counter()
    added = empty = lost = 0
    for row, parent, control in zip(rows, original, controls, strict=True):
        gold = {(tuple(e["predicate"]), role, tuple(s)) for e in row["gold"]["events"]
                for role, s in e["roles"].items()}
        before, old = classify(parent, gold)
        after, new = classify(control, gold)
        for key in gold:
            label = before[key] + ">" + after[key]
            flow[label] += 1
            if key[0][0] > key[2][0]:
                history[label] += 1
        added += len(new.keys() - old.keys())
        empty += sum(not new[p] for p in new.keys() - old.keys())
        lost += len(old.keys() - new.keys())
    return dict(flow=flow, history=history, added_predicates=added, added_empty=empty, lost_predicates=lost)


def verify_flow(movement, original, current):
    for side, record in enumerate((original, current)):
        counts = Counter()
        for key, n in movement["flow"].items():
            counts[key.split(">")[side]] += n
        require(counts == Counter(record["role_misses"], hit=record["role_hit"]), "unbalanced transitions")


def main():
    raw = audit.OUTPUT.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "evidence changed")
    doc = json.loads(raw)["measurement"]
    rows, _ = inputs()
    turns = [r["turns"] for r in rows]
    parent = measure(turns, route=audit.PARENT)["outputs"]
    original = doc["results"][audit.PARENT]["scores"]
    require(signature(parent) == original["prediction_sha256"], "parent changed")
    results = {}
    for arm in audit.CONTROLS:
        with intervene(arm):
            current = measure(turns, route=audit.PARENT)["outputs"]
        scores = doc["results"][arm]["scores"]
        require(signature(current) == scores["prediction_sha256"], "control changed")
        data = movements(rows, parent, current)
        verify_flow(data, original, scores)
        changes = recount(rows, current, parent)
        paired = doc["versus_modal"][arm]
        require(changes.keys() == paired["families"].keys(), "family mismatch")
        for name, counts in changes.items():
            require(encode(counts) == encode({k: paired["families"][name][k] for k in counts}),
                    "family recount mismatch")
        fields = ("role_hit", "role_predicted", "control_hit", "control_predicted", "role_gold")
        deleted = omissions({k: [v[f] for f in fields] for k, v in changes.items()})
        require(encode(deleted) == encode(paired["role_f1"]["excluded"]), "family exclusion mismatch")
        results[arm] = dict(data, excluded=deleted)
    sys.stdout.buffer.write(encode(dict(verified_sha256=PIN, movements=results)))


if __name__ == "__main__":
    main()
