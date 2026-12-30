"""Account for paired exact-role micro F1 changes on frozen dev projections."""
from collections import Counter

from s90_lanes.eval import api


def _counts(arm):
    metrics = arm["metrics"]
    gold, predicted, hit = (metrics["role_" + k] for k in ("gold", "predicted", "hit"))
    trace = arm["binding_trace"]
    outcomes = Counter(arm["outcomes"])
    extras = Counter(item[0] for item in trace["extras"].values())
    if (outcomes != Counter(metrics["role_misses"], hit=hit)
            or outcomes.total() != gold or len(trace["gold"]) != gold
            or extras != Counter(arm["false_positives"]) or extras.total() != predicted - hit
            or api._ratio(2 * hit, gold + predicted) != metrics["role_f1"]):
        raise ValueError("binding trace disagrees with frozen scores")
    return gold + predicted, hit


def role_effect(before, after):
    """Attribute direct hit repairs/losses and exact extras without counting miss migrations.

    Write D = gold + hits + extras. Cross multiplying 2*h1/D1 - 2*h0/D0
    gives (D0+D1-h0-h1)*delta_hits - (h0+h1)*delta_extras over D0*D1.
    Both coefficients are symmetric in the endpoints. This avoids a choice of
    bucket order and keeps the integer contributions additive before rounding.
    """
    left, right = before["binding_trace"], after["binding_trace"]
    if before["dialogues"] != after["dialogues"] or left["gold"] != right["gold"]:
        raise ValueError("different inputs for role attribution")
    d0, h0 = _counts(before)
    d1, h1 = _counts(after)
    # An empty denominator implies no gold on either side. F1 stays zero.
    denominator = d0 * d1 or 1
    hit_weight, extra_weight = d0 + d1 - h0 - h1, h0 + h1
    changes = Counter()
    misses = {k: dict(repaired=0, lost=0) for k in before["metrics"]["role_misses"]}
    extras = {k: dict(removed=0, added=0) for k in before["false_positives"]}
    for old, new, context in zip(before["outcomes"], after["outcomes"], left["gold"], strict=True):
        if (old == "hit") == (new == "hit"):
            continue
        bucket, action = (old, "repaired") if new == "hit" else (new, "lost")
        misses[bucket][action] += 1
        changes[action, bucket, *context, None] += 1
    for source, other, action in ((left, right, "removed"), (right, left, "added")):
        shared = set(other["selected"])
        for key, item in source["extras"].items():
            if key in other["extras"]:
                if item != other["extras"][key]:
                    raise ValueError("inconsistent classification of shared extra binding")
                continue
            bucket, event, *context = item
            extras[bucket][action] += 1
            changes[action, bucket, *context, event in shared] += 1

    for item in misses.values():
        item["numerator"] = hit_weight * (item["repaired"] - item["lost"])
    for item in extras.values():
        item["numerator"] = extra_weight * (item["removed"] - item["added"])
    numerator = 0
    for item in (*misses.values(), *extras.values()):
        numerator += item["numerator"]
        item["contribution"] = item["numerator"] / denominator
    if numerator != 2 * (h1 * d0 - h0 * d1):
        raise ValueError("role attribution does not reconcile")
    details = [dict(action=action, bucket=bucket, domain=domain, role=role, scope=scope,
                    shared_predicate=shared, count=n)
               for (action, bucket, domain, role, scope, shared), n in sorted(changes.items())]
    return dict(misses=misses, extras=extras, details=details, numerator=numerator,
                denominator=denominator, delta=numerator / denominator)
