"""Count structural loss floors on frozen dev projections. Returns no selected path."""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import sys

from scripts.audit_research_routes import encode, inputs, require, signature
from scripts.audit_frame_pack import OUTPUT, PARENT, conflicts
from s90_lanes.eval.worker import measure

PIN = "d96123299f179522bd3d134709da6840d53bfb60e0c7beac271e1a3e2896120b"


def frontier(nodes, edges):
    """Per turn, enumerate maximal sets. Return counts only, never the path."""
    require(len(nodes) <= 8 and len({p[0] for p in nodes}) <= 1, "unexpected turn")
    require(all(p != q and p in nodes and q in nodes for p, q in edges), "invalid conflict")
    counts = set()
    for size in range(len(nodes)+1):
        for subset in combinations(nodes, size):
            kept = set(subset)
            if any(p in kept and q in kept for p, q in edges):
                continue
            adjacent = {v for pair in edges if kept.intersection(pair) for v in pair}
            if nodes.keys() - kept - adjacent:
                continue
            # Each node carries predicate hit, predicted roles, hits and historical hits.
            unselected = [nodes[p] for p in nodes.keys() - kept]
            counts.add((sum(x[0] for x in unselected), sum(nodes[p][1] for p in kept),
                        sum(nodes[p][2] for p in kept), sum(nodes[p][3] for p in kept)))
    return sorted(counts)


def combine(turns, gold, parent_hits, parent_history):
    """Add counts before taking ratios. At equal output size only the most hits matter."""
    def maximum(preserve):
        states = {0: 0}
        for choices in turns:
            nxt = {}
            for lost, pred, hit, _ in choices:
                if preserve and lost:
                    continue
                for size, correct in states.items():
                    key = size + pred
                    nxt[key] = max(nxt.get(key, 0), correct + hit)
            states = nxt
        if not states:
            return None
        best = max(Fraction(2 * hit, n + gold) if n + gold else Fraction() for n, hit in states.items())
        return round(float(best), 8)

    floor = dict(predicate=sum(min(x[0] for x in t) for t in turns))
    for index, name, total in ((2, "role", parent_hits), (3, "history", parent_history)):
        floor[name] = total - sum(max(x[index] for x in t) for t in turns)
        require(floor[name] >= 0, "inconsistent parent counts")
    return dict(floor=floor, best_f1=maximum(False), no_predicate_loss_f1=maximum(True))


def recover(rows, outputs, cases):
    turns, constrained = [], []
    total = hit = history = 0
    for row, out, case in zip(rows, outputs, cases, strict=True):
        pairs = conflicts(out["events"])
        require(row["id"] == case["id"] and signature(row["turns"]) == case["input_sha256"]
                and signature(out) == case["parent_sha256"] and encode(pairs) == encode(case["conflicts"]),
                "identity or graph mismatch")
        gold = {tuple(e["predicate"]): e["roles"] for e in row["gold"]["events"]}
        total += sum(map(len, gold.values()))
        grouped = defaultdict(dict)
        for event in out["events"]:
            p = tuple(event["predicate"])
            roles = event["arguments"]
            correct = [a for a in roles if gold.get(p, {}).get(a["role"]) == a["span"]]
            past = sum(a["span"][0] < p[0] for a in correct)
            hit += len(correct)
            history += past
            grouped[p[0]][p] = int(p in gold), len(roles), len(correct), past
        for t, nodes in grouped.items():
            edges = [(a, b) for a, b in pairs if a[0] == t]
            choices = frontier(nodes, edges)
            turns.append(choices)
            if edges:
                constrained.append(dict(id=row["id"], turn=t, edges=len(edges),
                                        both_gold=sum(a in gold and b in gold for a, b in edges),
                                        unavoidable=min(x[0] for x in choices), distinct_counts=len(choices)))
    return dict(bounds=combine(turns, total, hit, history), constrained=constrained,
                parent_hits=hit, parent_history=history, role_gold=total,
                unavoidable_dialogues=len({r["id"] for r in constrained if r["unavoidable"]}))


def main():
    raw = OUTPUT.read_bytes()
    require(sha256(raw).hexdigest() == PIN, "panel evidence changed")
    doc = json.loads(raw)
    rows, _ = inputs()
    outputs = measure([r["turns"] for r in rows], route=PARENT)["outputs"]
    parent = doc["measurement"]["results"][PARENT]["scores"]
    require(signature(outputs) == parent["prediction_sha256"], "parent projection drift")
    changes = doc["measurement"]["changes"][doc["candidate"]]
    result = recover(rows, outputs, changes["ledger"]["cases"])
    require(result["parent_hits"] == parent["role_hit"] and result["role_gold"] == parent["role_gold"]
            and result["parent_history"] == parent["historical_role_hit"], "parent totals changed")
    sys.stdout.buffer.write(encode(dict(result, schema="s90.frame.pack.ceiling.v1", evidence_sha256=PIN)))


if __name__ == "__main__":
    main()
