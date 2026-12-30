"""Reconstruct D/E hits from arguments, allowing only ordering differences for hint controls."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json

from scripts.audit_research_routes import OUTPUT, encode, inputs, launch, reference, require, signature
from s90_lanes.eval.run import DECODER, infer

PIN = "c7060701118ce9a9f0742813112f7f0de8b159c655bee57084b12e36aa4f9cdd"


def permutations(left, right):
    def normalized(out):
        events = [dict(e, arguments=sorted(e["arguments"], key=encode)) for e in out["events"]]
        return dict(out, events=events, triples=sorted(out["triples"], key=encode))

    changed = events = 0
    for a, b in zip(left, right, strict=True):
        require(encode(normalized(a)) == encode(normalized(b)), "not just role order")
        changed += a != b
        events += sum(x != y for x, y in zip(a["events"], b["events"], strict=True))
    return dict(dialogues=changed, events=events)


def omissions(data):
    changes = {}
    for omit in data:
        hit, pred, old, before, gold = map(sum, zip(*(v for k, v in data.items() if k != omit),
                                                   strict=True))
        changes[omit] = round(2 * hit / (pred + gold) - 2 * old / (before + gold), 8)
    return changes


def recount(rows, original, default):
    def bindings(out):
        return {(tuple(e["predicate"]), tuple(a["span"]), a["role"])
                for e in out["events"] for a in e["arguments"]}

    changes = defaultdict(Counter)
    for row, a, b in zip(rows, original, default, strict=True):
        gold = {tuple(e["predicate"]): e for e in row["gold"]["events"]}
        roles = {(p, tuple(span), role) for p, e in gold.items() for role, span in e["roles"].items()}
        x, y = bindings(a), bindings(b)
        delta = changes[row["family"]]
        delta.update(role_gold=len(roles), role_hit=len(x & roles), role_predicted=len(x),
                     control_hit=len(y & roles), control_predicted=len(y), changed=int(x != y),
                     added_hit=len((x & roles) - y), lost_hit=len((y & roles) - x),
                     added_history_error=sum(s[0] < p[0] for p, s, _ in x - roles - y))
        assertions = [{tuple(e["predicate"]) for e in out["events"] if e["factuality"] == "asserted"}
                      for out in (a, b, row["gold"])]
        delta["added_false_assertion"] += len(assertions[0] - assertions[1] - assertions[2])
    return changes


def main(smoke):
    raw = OUTPUT.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "evidence changed")
    measured = json.loads(raw)["measurement"]
    if smoke:
        from s90_lanes.eval.dataset import read_rows
        train = read_rows("train")
        rows = [train[i] for i in (0, 60, 145)]
    else:
        rows, _ = inputs()
    route = "s90-integrated"
    default = infer(rows, DECODER, route)["outputs"]
    for name in ("d", "e"):
        actual = reference(name, rows)
        control = launch(name + "_hint", [r["turns"] for r in rows], 23)["outputs"]
        order = permutations(actual, control)
        changes = recount(rows, actual, default)
        if not smoke:
            for arm, outputs in ((name, actual), (name + "_hint", control), (route, default)):
                require(signature(outputs) == measured["results"][arm]["scores"]["prediction_sha256"],
                        "unmodified projection changed")
            evidence = measured["versus_default"][name]["families"]
            require(changes.keys() == evidence.keys(), "missing family")
            for family, counts in changes.items():
                require(encode(counts) == encode({k: evidence[family][k] for k in counts}),
                        "event recount mismatch")
        fields = ("role_hit", "role_predicted", "control_hit", "control_predicted", "role_gold")
        omitted = omissions({k: [v[f] for f in fields] for k, v in changes.items()})
        print(name, order, len(changes), min(omitted.values()), max(omitted.values()),
              sum(x["added_false_assertion"] for x in changes.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
