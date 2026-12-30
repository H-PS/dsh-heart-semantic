"""Independent paired revision probes, scored once after freezing the engine.

The labels are original synthetic data. No training/evaluation corpus, model
internals or replayed predictions are needed. The candidate only sees turns.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from scripts.audit_v3_scopes import infer
from s90_integrated.schema import validate_span, validate_turns

DATA = Path(__file__).resolve().parents[1] / "reports/s90-final/v3/REVISION7-cases.jsonl"
LOCK = "1179b4313199019dad44fd9a6000959d4738b8b36bebd10196c527d3b731eb34"
FACT = dict(self="asserted", plan="possible", other="asserted", quote="not_asserted",
            cancel="not_asserted", correction="not_asserted")
MARK = dict(cancel="cancelled", correction="retracted")


def locate(turns, turn, word):
    if type(turn) is not int or not 0 <= turn < len(turns):
        raise ValueError("invalid target turn")
    text = turns[turn]["text"]
    if not word or text.count(word) != 1:
        raise ValueError("expected a unique target")
    offset = len(text[:text.index(word)].encode("utf-16-le")) // 2
    return turn, offset, offset + len(word.encode("utf-16-le")) // 2


def labels(row):
    turns = validate_turns(row["turns"])
    if turns != row["turns"] or any(t["speaker"] not in {"user", "assistant"} for t in turns):
        raise ValueError("unexpected input fields")
    if any(type(i) is not int or not 0 <= i < len(turns) for i in row["deny"]):
        raise ValueError("invalid excluded turn")
    result = {}
    for target in row["targets"]:
        kind, i = target["kind"], target["turn"]
        key = locate(turns, i, target["word"])
        if key in result or kind not in FACT or (kind == "self" and i in row["deny"]):
            raise ValueError("inconsistent label")
        if kind in MARK:
            j = target["index"]
            locate(turns, j, target["cue"])
            if i >= j or turns[i]["speaker"] != turns[j]["speaker"]:
                raise ValueError("invalid control")
            if kind == "cancel":
                for turn in (i, j):
                    locate(turns, turn, target["name"])
        result[key] = target
    return result


def load_cases(data):
    if sha256(data.replace(b"\r\n", b"\n")).hexdigest() != LOCK:
        raise ValueError("probe digest mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    families = defaultdict(list)
    for row in rows:
        labels(row)
        families[row["family"]].append(row["arm"])
    if len(families) != 24 or any(sorted(v) != [0, 1] for v in families.values()):
        raise ValueError("expected 24 pairs")
    return rows


def confirmed(turns, target, event):
    trace = event.get("revision_provenance", {})
    kind = target["kind"]
    if (trace.get("confirmed") is not True or trace.get("type") != kind
            or event.get(MARK[kind]) is not True or "span" not in trace
            or any(event.get(flag) for typ, flag in MARK.items() if typ != kind)):
        return False
    i, start, end = validate_span(trace["span"], turns)
    j, lo, hi = locate(turns, target["index"], target["cue"])
    return i == j and start <= lo < hi <= end


def linked(turns, target, event):
    trace = event.get("revision_provenance", {}).get("target")
    if not isinstance(trace, dict) or not {"original", "mention"} <= trace.keys():
        return False
    return all(tuple(validate_span(trace[slot], turns)) == locate(turns, i, target["name"])
               for slot, i in (("original", target["turn"]), ("mention", target["index"])))


def predict(turns, inference):
    # Two owners plus an interleaved replay. Selection must be invariant to
    # perspective, and the first owner's views must survive a second call.
    first = inference(turns, "user")
    second = inference(turns, "assistant")
    if first != inference(turns, "user"):
        raise RuntimeError("non-deterministic replay")
    events, _, candidates = first
    if events != second[0] or candidates != second[2]:
        raise RuntimeError("owner changed semantics")
    life, wrong = set(), []
    for owner, (_, views, _) in (("user", first), ("assistant", second)):
        for key in sorted(views["life"]):
            if turns[key[0]]["speaker"] != owner:
                wrong.append((key, owner))
            else:
                life.add(key)
    return events, candidates, life, wrong


def transitions(row, final, inference=infer):
    """Measure actual removal separately from events never admitted to Life."""
    counts, errors = Counter(), []
    for key, target in labels(row).items():
        if target["kind"] not in MARK:
            continue
        index = target["index"]
        old = predict(row["turns"][:index], inference)
        counts["calls"] += 3
        after = final
        suffix = index + 1 < len(row["turns"])
        if suffix:
            after = predict(row["turns"][:index + 1], inference)
            counts["calls"] += 3
            counts["with_suffix"] += 1
        counts["controls"] += 1
        counts["before_matched"] += key in old[0]
        before = key in old[2] and old[0][key]["memory_eligible"]
        counts["before_personal"] += before

        def removed(run):
            event = run[0].get(key)
            if not event or event["factuality"] != "not_asserted":
                return False
            if not confirmed(row["turns"], target, event):
                return False
            return not any(k[0] == key[0] and (e["memory_eligible"] or k in run[2])
                           for k, e in run[0].items())

        immediate, durable = removed(after), removed(final)
        counts["immediate"] += immediate
        counts["withdrawn_personal"] += before and immediate and durable
        counts["persisted"] += suffix and immediate and durable
        counts["lost_revision"] += suffix and immediate and not durable
        counts["prefix_wrong_owner"] += len(old[3]) + (len(after[3]) if suffix else 0)
        if not immediate or not durable:
            errors.append((key, "failed_removal" if not immediate else "lost_revision"))
    return counts, errors


def score(row, inference=infer):
    gold = labels(row)
    turns = row["turns"]
    before = json.dumps(turns, sort_keys=True)
    final = predict(turns, inference)
    events, candidates, life, wrong = final
    if before != json.dumps(turns, sort_keys=True):
        raise RuntimeError("input mutation")
    trajectory, issues = transitions(row, final, inference)
    if before != json.dumps(turns, sort_keys=True):
        raise RuntimeError("input mutation")
    counts = Counter(cases=1, targets=len(gold), wrong_owner=len(wrong), calls=3)
    counts.update(trajectory)
    errors = issues + [(key, "wrong_owner_" + owner) for key, owner in wrong]
    if counts["prefix_wrong_owner"]:
        errors.append((None, "prefix_wrong_owner"))
    positive = set()
    expected = {key for key, t in gold.items() if t["kind"] in MARK}
    invalid = set(row["deny"]) | {key[0] for key, t in gold.items() if t["kind"] != "self"}
    required = {key for key, t in gold.items() if t["kind"] == "self"}
    for key, target in gold.items():
        kind = target["kind"]
        counts[kind] += 1
        event = events.get(key)
        if event is None:
            reason = "rejected" if key in candidates else "no_candidate"
            counts[reason] += 1
            errors.append((key, reason))
            continue
        counts["matched"] += 1
        if event["factuality"] == FACT[kind]:
            counts["fact_ok"] += 1
            counts[kind + "_fact_ok"] += 1
        else:
            errors.append((key, "fact_" + event["factuality"]))
        if key in expected:
            if confirmed(turns, target, event):
                positive.add(key)
                counts[kind + "_confirmed"] += 1
                if kind == "cancel":
                    if linked(turns, target, event):
                        counts["exact_link"] += 1
                    else:
                        errors.append((key, "missing_or_wrong_link"))
            else:
                errors.append((key, "unconfirmed"))
    for key, event in events.items():
        if (event.get("revision_provenance", {}).get("confirmed") is True
                or any(event.get(flag) for flag in MARK.values())) and key not in positive:
            counts["false_confirmation"] += 1
            errors.append((key, "false_confirmation"))
    eligible = {key for key, event in events.items() if event["memory_eligible"]}
    for name, keys in (("life", life), ("eligible", eligible)):
        counts[name + "_kept"] += len(required & keys)
        missed = required - keys
        errors.extend((key, "missed_" + name) for key in sorted(missed))
        unsafe = {key for key in keys if key[0] in invalid}
        counts[name + "_unsafe"] += len(unsafe)
        counts[name + "_stale"] += sum(key[0] in {k[0] for k in expected} for key in unsafe)
        errors.extend((key, "unsafe_" + name) for key in sorted(unsafe))
    counts["strict"] = int(not errors)
    counts["revision_ok"] = int(positive == expected and not counts["false_confirmation"])
    return counts, errors


def evaluate(rows, inference=infer):
    total, groups, failures = Counter(), defaultdict(Counter), {}
    pairs = defaultdict(list)
    for row in rows:
        counts, errors = score(row, inference)
        family = row["family"]
        groups[family.split("/")[0]].update(counts)
        total.update(counts)
        pairs[family].append(counts)
        if errors:
            failures[f"{family}/{row['arm']}"] = errors
    for family, arms in pairs.items():
        if len(arms) != 2:
            raise ValueError("incomplete pair")
        for metric in ("strict", "revision_ok"):
            value = int(all(arm[metric] for arm in arms))
            total["paired_" + metric] += value
            groups[family.split("/")[0]]["paired_" + metric] += value
    return dict(sha256=LOCK, total=total, groups=groups, failures=failures)


if __name__ == "__main__":
    print(json.dumps(evaluate(load_cases(DATA.read_bytes())), sort_keys=True, indent=2))
