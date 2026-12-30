"""Dev-only error attribution and sensitivity to repeated dialogue families."""
from collections import Counter, defaultdict

from s90_lanes.eval import api, recompute


def _extra_bucket(gold, predicate, role, span):
    if predicate not in gold:
        return "wrong_predicate" if gold else "negative"
    if role not in gold[predicate]["roles"]:
        return "absent_label"
    if span[0] != gold[predicate]["roles"][role][0]:
        return "wrong_turn"
    return "wrong_span"


def _source_bucket(event, found):
    if found is None:
        return "no_predicate"
    if found.get("source_span") is None:
        return "missing"
    t, start, end = event["source_span"]
    turn, left, right = found["source_span"]
    if t != turn:
        return "other_turn"
    if (start, end) == (left, right):
        return "hit"
    return "overlap" if max(start, left) < min(end, right) else "disjoint"


def collect(rows, outputs, metrics):
    """Split exact role false positives and source errors after scorer validation."""
    extra = Counter(dict.fromkeys(("negative", "wrong_predicate", "absent_label",
                                   "wrong_turn", "wrong_span"), 0))
    sources = Counter(dict.fromkeys(("hit", "no_predicate", "missing", "other_turn",
                                     "overlap", "disjoint"), 0))
    eligibility = Counter(dict.fromkeys(("positive", "retained", "false_positive",
                                         "unlabelled", "wrong_predicate"), 0))
    families = defaultdict(Counter)
    grants = {}
    # Private alignment data, excluded from the published arms. The gold order
    # follows lab._trace. An extra binding also needs its exact span to detect
    # replacements within a bucket with an unchanged total.
    trace = dict(gold=[], extras={}, selected=[])
    for index, (row, output) in enumerate(zip(rows, outputs, strict=True)):
        gold = {tuple(e["predicate"]): e for e in row["gold"]["events"]}
        found = {tuple(e["predicate"]): e for e in output["events"]}
        expected, predicted = recompute._bindings(row["gold"]), recompute._bindings(output)
        families[row.get("family")].update(gold=len(expected), predicted=len(predicted),
                                           hit=len(expected & predicted))
        def event_key(predicate):
            return ",".join(map(str, (index, *predicate)))

        def context(predicate, role, span):
            return [row.get("domain", "daily"), role, "history" if span[0] < predicate[0] else "local"]

        trace["selected"].extend(event_key(p) for p in sorted(found))
        trace["gold"].extend(context(*item) for item in sorted(expected))
        for predicate, role, span in sorted(predicted - expected):
            bucket = _extra_bucket(gold, predicate, role, span)
            extra[bucket] += 1
            key = event_key(predicate)
            binding = ",".join(map(str, (key, role, *span)))
            trace["extras"][binding] = [bucket, key, *context(predicate, role, span)]
        for predicate, event in gold.items():
            if "source_span" in event:
                sources[_source_bucket(event, found.get(predicate))] += 1
            if event.get("memory_eligible") is True:
                eligibility["positive"] += 1
        for predicate, event in found.items():
            if event.get("memory_eligible") is not True:
                continue
            if predicate not in gold:
                bucket = "wrong_predicate"
            elif gold[predicate].get("memory_eligible") is None:
                bucket = "unlabelled"
            else:
                bucket = "retained" if gold[predicate]["memory_eligible"] is True else "false_positive"
            eligibility[bucket] += 1
            # Internal join key only. Include grants outside the labelled events,
            # where attribute accuracy cannot reveal a new positive decision.
            key = event_key(predicate)
            grants[key] = dict(bucket=bucket, source=event.get("source"), span=event.get("source_span"),
                               roles=sorted((a["role"], a["span"]) for a in event["arguments"]))
    accuracy = api._ratio(sources["hit"], sources.total()) if sources.total() else None
    if (accuracy != metrics["source_span_accuracy"]
            or extra.total() != metrics["role_predicted"] - metrics["role_hit"]
            or any(sum(group[key] for group in families.values()) != metrics["role_" + key]
                   for key in ("gold", "predicted", "hit"))):
        raise ValueError("error breakdown inconsistent with frozen scores")
    # First occurrence order is fixed by the input fingerprint. Never export family names.
    return dict(false_positives=dict(extra), source_spans=dict(sources), eligibility=dict(eligibility), grants=grants,
                family_counts=None if None in families else list(families.values()), binding_trace=trace)


def grant_changes(before, after):
    """Compare explicit grants on identical dialogue/predicate pairs, including false positives."""
    def buckets(left, right):
        return dict(Counter(left[key]["bucket"] for key in left.keys() - right.keys()))

    kept = before.keys() & after.keys()
    return dict(added=buckets(after, before), removed=buckets(before, after), kept=len(kept),
                roles_changed=sum(before[k]["roles"] != after[k]["roles"] for k in kept),
                source_changed=sum(any(before[k][f] != after[k][f] for f in ("source", "span"))
                                   for k in kept))


def _f1(counts):
    return api._ratio(2 * counts["hit"], counts["gold"] + counts["predicted"])


def family_effect(left, right):
    """Describe paired changes, then recompute micro F1 omitting each family once."""
    old, new = left["family_counts"], right["family_counts"]
    if old is None and new is None:
        return None
    if old is None or new is None or len(old) != len(new):
        raise ValueError("inconsistent family counts")
    totals = [Counter({key: arm["metrics"]["role_" + key] for key in ("gold", "predicted", "hit")})
              for arm in (left, right)]
    directions = Counter(dict.fromkeys(("improved", "regressed", "unchanged", "no_gold"), 0))
    deleted = []
    for before, after in zip(old, new, strict=True):
        if before["gold"] != after["gold"]:
            raise ValueError("inconsistent family gold counts")
        delta = _f1(after) - _f1(before)
        if not before["gold"]:
            directions["no_gold"] += 1
        elif delta == 0:
            directions["unchanged"] += 1
        else:
            directions["improved" if delta > 0 else "regressed"] += 1
        if totals[0]["gold"] > before["gold"]:
            prior, current = totals[0] - Counter(before), totals[1] - Counter(after)
            deleted.append(round(_f1(current) - _f1(prior), 6))
    return dict(directions, leave_one_out_min=min(deleted, default=None),
                leave_one_out_max=max(deleted, default=None))
