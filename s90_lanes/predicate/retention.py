"""Experimental suffix-only admission after local segment voting.

Only the last 50 validated turns may affect the result. Unlike turn-credit/1
there is no replay of expired demands or question features across the cut.
"""
from s90_integrated.schema import validate_turns

from . import consensus, fusion, window

POLICY = "suffix-layers/1"
ORDERS = ("oldest", "newest", "strength")


def allocate(groups, order="oldest"):
    """Max-min counts with an explicit tie rule for the last incomplete layer."""
    if order not in ORDERS or len(groups) > window.HORIZON:
        raise ValueError("invalid window or tie policy")
    if any(len(group) > fusion._PER_TURN for group in groups):
        raise ValueError("unbounded local proposals")
    counts = [0] * len(groups)
    remaining = window.CAPACITY
    for rank in range(fusion._PER_TURN):
        eligible = [index for index, group in enumerate(groups) if rank < len(group)]
        if not remaining or not eligible:
            break
        if len(eligible) > remaining:
            if order == "newest":
                eligible.reverse()
            elif order == "strength":
                eligible.sort(key=lambda index: priority(groups[index][rank])[:2])
        for index in eligible[:remaining]:
            counts[index] += 1
        remaining -= min(remaining, len(eligible))
    return counts


def priority(row):
    return consensus.ALT in row["evidence"], -row["score"], row["span"]


def _rank_groups(turns, start=0):
    models = consensus.load_models()
    groups = []
    for index in range(start, len(turns)):
        pool = window._pool(turns, index)
        ranked = window._rank(turns[index], pool, models) if pool else []
        groups.append(sorted(ranked, key=priority))
    return groups


def _retain(groups, counts, first, order):
    result = []
    discarded = active_losses = 0
    for index, (group, count) in enumerate(zip(groups, counts, strict=True), first):
        discarded += len(group) - count
        active_losses += sum(consensus.ALT not in item["evidence"] for item in group[count:])
        for item in sorted(group[:count], key=lambda row: row["span"]):
            result.append(dict(item, span=[index, *item["span"][1:]]))
    return result, dict(policy=POLICY, order=order, first_turn=first, proposed=len(result),
                        trimmed=discarded, active_trimmed=active_losses, replayed=0)


def predict(turns, *, order="oldest"):
    if order not in ORDERS:
        raise ValueError("invalid tie policy")
    clean = validate_turns(turns)
    suffix = clean[-window.HORIZON:]
    groups = _rank_groups(suffix)
    return _retain(groups, allocate(groups, order), len(clean) - len(suffix), order)
