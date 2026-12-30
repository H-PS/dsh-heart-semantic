"""Independent offline target and delivery recount. Uses no decoder or reviewer."""
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
HASHES = {
    "controls": "e858cf8c3bae7a818881b2a151721d867d6c43db3c7f28c8032edca38a276d87",
    "passage": "ca755c700e1846e9d0ce03f57b74640434ff15bd58e0d366afef37dfc96d8446",
    "evidence": "7b8d926456185de0e707875af5bff8d0090c25aef4d0f85707dd271339305da7",
}
BASE = ("visible", "selected", "eligible", "life", "own", "covered", "pas", "recall", "shadow", "bounded")


def load(name):
    raw = (ROOT / f"PERSONAL70-{name}.json").read_bytes()
    if sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError("unrecognized input " + name)
    return json.loads(raw)


def canonical(doc):
    return json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def availability(case, count):
    """Trace the exact target and current reply chains in the short public controls.

    A repeated delivery consumes a clock tick but cannot reorder a message.
    An expired or replaced parent invalidates its complete reply chain.
    """
    prefix = case["rows"][:count]
    unique = {(r["id"], r["version"]): r for r in prefix}
    if len(unique) > 50:
        raise ValueError("outside short controls")
    current = next(reversed(unique))
    latest = {i: v for i, v in unique}

    def accessible(ref, *, context):
        seen = set()
        while ref:
            if ref in seen:
                raise ValueError("cyclic reply")
            seen.add(ref)
            row = unique.get(ref)
            if (not row or latest[ref[0]] != ref[1] or row.get("withdrawn")
                    or row["speaker"] != "user" or row.get("world", "conversation") != "conversation"
                    or row.get("expires_at", float("inf")) <= 99 + count
                    or ((context or ref != current) and not row["allow_context"])):
                return False
            ref = tuple(row.get("reply_to", ()))
        return True

    target = tuple(case["target"])
    authorized = accessible(current, context=False)
    return (authorized, authorized and accessible(target, context=False),
            authorized and accessible(target, context=True))


def check_trial(obs, authorized, context):
    accepted, chosen = obs["evidence"], obs["selected"]
    if accepted and not (context and obs["life"] and obs["eligible"] and chosen):
        raise ValueError("unsupported admission")
    reasons = obs["reasons"]
    if (type(reasons) is not list or any(type(r) is not str or not r.strip() for r in reasons)
            or len(set(reasons)) != len(reasons) or bool(reasons) != (chosen and not accepted)):
        raise ValueError("veto mismatch")
    total, used = obs["total_decisions"], obs["total_admitted"]
    if (type(total) is not int or type(used) is not int or used < int(accepted)
            or total - used < int(chosen and not accepted) or (not authorized and total)):
        raise ValueError("impossible decision counts")


def recount(controls, original, candidate=None):
    cases = controls["cases"]
    subsets = {group: {k for k, v in cases.items() if v["group"] == group}
               for group in controls["groups"]}
    for group, label in controls["groups"].items():
        subsets.setdefault(label, set()).update(subsets[group])
    subsets["all"] = set(cases)
    if set(original["runs"]) != set(cases):
        raise ValueError("unexpected baseline grid")
    record = candidate if candidate is not None else original
    if (record["policy"] != ("evidence" if candidate is not None else "passage")
            or record["controls"] != HASHES["controls"]
            or type(record["generated"]) is not int or record["generated"] != 0):
        raise ValueError("invalid policy, controls or call count")
    if candidate is not None:
        if candidate["baseline"] != sha256(canonical(original).encode()).hexdigest():
            raise ValueError("wrong baseline")
        if set(record["runs"]) != set(cases):
            raise ValueError("unexpected trial grid")

    fields = BASE + (("evidence",) if candidate is not None else ())
    expected_keys = set(fields) | {"legacy"}
    if candidate is not None:
        expected_keys.update(("reasons", "total_decisions", "total_admitted"))
    deliveries = 0
    calls = 0
    for name, case in cases.items():
        entry = record["runs"][name]
        baseline = original["runs"][name]
        if set(entry) != {"steps", "cold"} or len(entry["steps"]) != len(case["rows"]) or not entry["cold"]:
            raise ValueError("wrong delivery grid")
        for i, row in enumerate(case["rows"]):
            deliveries += 1
            active = row["speaker"] == "user" and not row.get("withdrawn")
            calls += int(active)
            if (entry["steps"][i] is not None) != active:
                raise ValueError("missing or unexpected observation")
        pairs = zip(baseline["steps"] + [baseline["cold"]], entry["steps"] + [entry["cold"]], strict=True)
        for step, (old, obs) in enumerate(pairs, start=1):
            if old is None or obs is None:
                if old is not obs:
                    raise ValueError("changed control")
                continue
            if set(obs) != expected_keys or any(type(obs[field]) is not bool for field in fields):
                raise ValueError("invalid decision")
            if canonical(old) != canonical({key: obs[key] for key in old}):
                raise ValueError("changed diagnostic or legacy consumer")
            authorized, visible, context = availability(case, min(step, len(case["rows"])))
            if obs["visible"] != visible or (not visible and any(obs[k] for k in fields)):
                raise ValueError("inconsistent target availability")
            if ((obs["life"] or obs["eligible"]) and not obs["selected"]) or (obs["own"] and not obs["life"]):
                raise ValueError("inconsistent consumer decision")
            if candidate is not None:
                check_trial(obs, authorized, context)

    summary, changes = {}, {}
    for path in ("live", "cold"):
        timing = record["timing"][path]
        expected = (deliveries, calls) if path == "live" else (len(cases), len(cases))
        if any(type(timing[f]) is not int for f in ("n", "calls")) or (timing["n"], timing["calls"]) != expected:
            raise ValueError("wrong delivery counts")
        endpoint = {k: v["cold"] if path == "cold" else v["steps"][-1] for k, v in record["runs"].items()}
        hits = {f: {name for name, obs in endpoint.items() if obs[f]} for f in fields}
        summary[path] = {}
        for group, members in subsets.items():
            counts = {f: len(members & keys) for f, keys in hits.items()}
            counts["n"] = len(members)
            if candidate is not None:
                for field in ("total_decisions", "total_admitted"):
                    counts[field] = sum(endpoint[name][field] for name in members)
            summary[path][group] = counts
        if any(hits[f] & (subsets["hidden"] | subsets["deny_all"]) for f in fields):
            raise ValueError("unavailable target")
        changes[path] = {}
        for field in ("life", "pas", "eligible", "evidence"):
            if field not in hits:
                continue
            stats = dict(exposed=sorted(hits[field] & subsets["restrict"]),
                         lost=sorted(subsets["allow"] - hits[field]))
            if path == "live":
                # A later caption can invalidate an earlier assertion. Count
                # pre-caption visibility separately from final exposure.
                ever = {k for k in cases if any(o and o[field] for o in record["runs"][k]["steps"])}
                stats.update(earlier_only=sorted((ever - hits[field]) & subsets["restrict"]),
                             later_hidden=sorted((ever - hits[field]) & (subsets["hidden"] | subsets["deny_all"])))
            changes[path][field] = stats
    if canonical(summary) != canonical(record["summary"]):
        raise ValueError("independent count mismatch")
    return changes


def audit():
    data, base, trial = load("controls"), load("passage"), load("evidence")
    recount(data, base)
    result = recount(data, base, trial)
    # Count every active delivery, with no assumption that an earlier
    # snapshot should already reflect a correction arriving later.
    live = [step for entry in trial["runs"].values() for step in entry["steps"] if step]
    totals = {k: sum(step[k] for step in live) for k in (*BASE, "evidence", "total_decisions", "total_admitted")}
    result["all_active_steps"] = dict(n=len(live), **totals)
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), ensure_ascii=False, sort_keys=True, indent=2))
