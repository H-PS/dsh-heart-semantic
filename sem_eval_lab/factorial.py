"""Paired lane upgrades with every other lane held at a specified revision."""
from fractions import Fraction
from itertools import combinations
from math import comb, factorial, isfinite


LANES = "ABCD"


def subsets(lanes):
    """Canonical subsets of upgraded lanes. The empty set uses all old pins."""
    for size in range(len(lanes) + 1):
        for group in combinations(lanes, size):
            yield "".join(group)


def configuration(updated):
    if not updated:
        return "previous"
    return "ABCD" if updated == LANES else "new-" + updated


def version_grid(previous, current):
    """Always include all four lanes, changing only which pin each uses."""
    if set(previous) != set(LANES) or set(current) != set(LANES):
        raise ValueError("expected two complete four-lane cards")
    return {configuration(group): {lane: (current if lane in group else previous)[lane]
                                    for lane in LANES}
            for group in subsets(LANES)}


def _edges(lanes, lane):
    for old in subsets(lanes.replace(lane, "")):
        new = "".join(k for k in lanes if k in old or k == lane)
        yield old, new


def _number(value):
    return int(value) if value.denominator == 1 else round(float(value), 9)


def decompose(values, lanes=LANES):
    """Average each marginal over upgrade orders, preserving the signed total.

    Every background of size k occurs in k! (n-k-1)! orders. Use exact
    arithmetic on the scorer's reported decimals until presentation.
    """
    if not lanes or lanes not in subsets(LANES) or set(values) != set(subsets(lanes)):
        raise ValueError("expected a complete factorial design")
    if any(x is not None and (type(x) not in (int, float) or not isfinite(x))
           for x in values.values()):
        raise ValueError("expected finite metric values")
    if None in values.values():
        return None
    levels = {k: Fraction(str(v)) for k, v in values.items()}
    n = len(lanes)
    credits, ranges = {}, {}
    for lane in lanes:
        effects = {before: levels[after] - levels[before] for before, after in _edges(lanes, lane)}
        credits[lane] = sum(delta / (n * comb(n - 1, len(before)))
                            for before, delta in effects.items())
        ranges[lane] = dict(min=_number(min(effects.values())), max=_number(max(effects.values())),
                            first=_number(effects[""]), last=_number(effects[lanes.replace(lane, "")]))
    delta = levels[lanes] - levels[""]
    if sum(credits.values()) != delta:
        raise ValueError("inconsistent marginal attribution")
    return dict(delta=_number(delta), contributions={k: _number(v) for k, v in credits.items()},
                margins=ranges)


def _measurements(arm):
    metrics = arm["metrics"]
    fields = ("predicate_candidate_recall", "argument_oracle_coverage", "predicate_f1",
              "role_hit", "role_precision", "role_recall", "role_f1", "historical_role_f1",
              "historical_role_hit", "strict_complete_event_accuracy", "turn_accuracy",
              "matched_status_accuracy", "source_span_accuracy", "negative_accuracy", "refusal_rate")
    result = {field: metrics[field] for field in fields}
    result["role_false_positives"] = metrics["role_predicted"] - metrics["role_hit"]
    result.update({"pool_sizes." + name: size for name, size in arm["pool_sizes"].items()})
    for key in ("role_misses", "attribute_misses", "false_positives", "source_spans", "eligibility"):
        group = metrics[key] if key in metrics else arm[key]
        result.update({key + "." + name: value for name, value in group.items()})
    for group, key in (("by_role", "f1"), ("by_domain", "role_f1")):
        result.update({group + "." + name: v[key] for name, v in metrics[group].items()})
    return result


def analyze(arms, keys, projected=(), *, presence=False):
    """Vary either lane presence on the business base or revisions in a four-way merge."""
    if presence and projected:
        raise ValueError("presence comparisons require a route available on the base")
    result = {}
    for key in keys:
        fixed = "A" if key in projected else ""
        lanes = LANES[len(fixed):]
        lookup = {group: ((group or "base") if presence else configuration(fixed + group)) + "/" + key
                  for group in subsets(lanes)}
        missing = [path for path in lookup.values() if path not in arms]
        if missing:
            result[key] = dict(complete=False, missing=missing)
            continue
        measured = {group: _measurements(arms[path]) for group, path in lookup.items()}
        fields = measured[""].keys()
        if any(row.keys() != fields for row in measured.values()):
            raise ValueError("inconsistent factorial metric fields")
        effects = {field: decompose({k: row[field] for k, row in measured.items()}, lanes)
                   for field in fields}
        changed = {lane: [lookup[before].split("/")[0] for before, after in _edges(lanes, lane)
                          if arms[lookup[before]]["predictions"] != arms[lookup[after]]["predictions"]]
                   for lane in lanes}
        sensitive = [field for field, effect in effects.items() if effect is not None and
                     any(m["min"] != m["max"] for m in effect["margins"].values())]
        result[key] = dict(complete=True, fixed_current=fixed, varying=lanes,
                           orders=factorial(len(lanes)), contexts_per_lane=len(lookup) // 2,
                           projection_changes=changed, context_sensitive=sensitive, effects=effects)
    return result
