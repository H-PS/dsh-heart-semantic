"""Recount the retired BLIND57 archive without running a decoder or the original scorer.

Only the projected spans, hashes of eligible frames and final-turn facts are
recoverable. A zero-score derived edge is diagnostic coverage, and is never
available to the role selector. Scores of the ordinary edges were not stored.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from scripts import blind57_data
from scripts.verify_blind55 import FIELDS, edge_sets

FOLDER = Path(__file__).resolve().parents[1] / "reports/s90-final/v3"
FREEZE = "52d57a6b31202824283f86e3111d6de0df9051eb68a25a5be328e585b4791219"
RESULT = "0aa0ee6c72159b7df8e9800a0ee7a7f0f3e567193ca90080b5d643d96fc218a6"


def require(ok, field):
    if not ok:
        raise ValueError("BLIND57 mismatch in " + field)


def read(name, expected):
    raw = (FOLDER / ("BLIND57-" + name + ".json")).read_bytes()
    require(sha256(raw).hexdigest() == expected, name)
    return json.loads(raw)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def extract(row, obs):
    """Recheck projected UTF-16 geometry, structural bounds and trace relationships."""
    def coordinate(value):
        require(type(value) is list and len(value) == 3 and all(type(n) is int for n in value),
                "span type")
        return tuple(value)

    candidates, events, eligible, pool, emitted = edge_sets(row, {k: obs[k] for k in FIELDS})
    facts = {coordinate(f["predicate"]): f for f in obs["facts"]}
    require(facts.keys() == events and len(facts) == len(obs["facts"]), "events")
    require(all(type(f["negated"]) is bool and type(f["quoted"]) is bool
                and f["factuality"] in {"asserted", "not_asserted", "unknown", "possible"}
                for f in facts.values()), "fact fields")
    writable = obs["writable"]
    require(len(writable) >= len(eligible) and all(re.fullmatch("[a-f0-9]{64}", h) for h in writable),
            "writable hash")
    require(all(facts[p]["factuality"] == "asserted" for p in eligible), "eligible")
    pairs, derived, active = (set((coordinate(p), coordinate(s)) for p, s in obs[k])
                              for k in ("pairs", "derived", "active"))
    require(all(len(obs[k]) == len(items) for k, items in
                (("pairs", pairs), ("derived", derived), ("active", active))), "duplicate edge")
    location_turns = set()
    for place, obj in pairs:
        t = place[0]
        require(t == obj[0] and t not in location_turns and place[2] < obj[1], "pair order")
        location_turns.add(t)
        for turn, left, right in (place, obj):
            require(0 <= turn < len(row["turns"]), "pair index")
            raw = row["turns"][turn]["text"].encode("utf-16-le")
            require(0 <= left < right <= len(raw) // 2, "pair bounds")
            raw[2*left:2*right].decode("utf-16-le")
    require({s for _, s in derived} <= {place for place, _ in pairs}, "pair provenance")
    require(active <= derived <= pool and not (derived - active) & emitted, "inactive emission")
    return candidates, events, eligible, pool, emitted, facts, pairs, derived, active


def count(rows, archive, baseline):
    groups, diagnostics, successes = defaultdict(Counter), Counter(), defaultdict(set)
    for row, obs, prior in zip(rows, archive, baseline, strict=True):
        cand, selected, eligible, pool, emitted, facts, pairs, derived, active = extract(row, obs)
        p, s = row["predicate"], row["source"]
        target = p, s
        positive = row["positive"]
        gold = {target} if positive else set()
        hit, wrong = emitted & gold, emitted - gold
        before = {(tuple(q), tuple(a)) for q, a in prior["emitted"]}
        old, new = Counter(prior["writable"]), Counter(obs["writable"])
        paired = (s, row["theme"]) in pairs
        exact = emitted == gold
        if exact:
            successes[row["family"]].add(positive)
        cells = Counter(cases=1, gold=int(positive), annotated=1,
                        proposed=int(p in cand), selected=int(p in selected),
                        offered=len(pool), covered=len(gold & pool), predicted=len(emitted),
                        hit=len(hit), wrong=len(wrong), wrong_predicate=sum(q != p for q, _ in wrong),
                        wrong_source=sum(q == p for q, _ in wrong),
                        wrong_eligible=sum(q in eligible for q, _ in wrong),
                        exact=int(exact), negative_alarm=int(not positive and not exact),
                        extractions=len(pairs), exact_pair=int(paired),
                        derived_rows=int(bool(derived)), active_rows=int(bool(active)),
                        derived_edges=len(derived), active_edges=len(active),
                        derived_emitted=len(derived & emitted), source_derived=int(target in derived),
                        source_active=int(target in active), exposed_active=int(paired and target in active),
                        exposed_emitted=int(paired and target in active and target in emitted),
                        all_writable=new.total(), writable_added=(new-old).total(),
                        writable_lost=(old-new).total(), new_hit=len(hit-before),
                        lost_hit=len((before & gold)-hit), new_wrong=len(wrong-before),
                        lost_wrong=len((before-gold)-wrong))
        if positive:
            stages = (("no_predicate", p in cand), ("not_selected", p in selected),
                      ("no_argument", target in pool), ("wrong_choice", bool(hit)))
            cells["positive_" + next((k for k, ok in stages if not ok), "hit")] += 1
            reachable = target in pool and p in selected
            cells["reachable"] = int(reachable)
            if reachable:
                category = ("ordinary" if target not in derived else
                            "active" if target in active else "inactive")
                diagnostics["reachable_" + category] += 1
        group = row["group"]
        if group in ("denial", "quote"):
            flag, fact = (("negated", "not_asserted") if group == "denial" else ("quoted", "unknown"))
            observed = facts.get(p, {})
            marked = observed.get(flag, False)
            correct = marked and observed.get("factuality") == fact and p not in eligible
            cells.update(risk_rows=1, target_eligible=int(p in eligible), risk_correct=int(correct))
            diagnostics[group + "_marked"] += int(marked)
            diagnostics[group + "_" + observed.get("factuality", "missed")] += 1
        speaker = row["turns"][s[0]]["speaker"]
        for key in ("all", row["length"], group, "positive" if positive else "negative",
                    "same" if speaker == row["turns"][-1]["speaker"] else "other"):
            groups[key].update(cells)
    groups["all"]["pair_exact"] = sum(len(sides) == 2 for sides in successes.values())
    return {k: dict(v) for k, v in groups.items()}, diagnostics


def verify():
    pin, result = read("freeze", FREEZE), read("results", RESULT)
    data = Path(blind57_data.__file__).read_bytes()
    require(sha256(data).hexdigest() == pin["files"]["scripts/blind57_data.py"], "cases script")
    rows = list(blind57_data.cases())
    require(len(rows) == pin["cases"] == 48 and digest(rows) == pin["inputs"], "rows")
    arms = result["arms"]
    require(result["freeze"] == FREEZE and set(pin["arms"]) == arms.keys()
            and result["calls"] == 192 and result["generated"] == 0, "experiment")
    baseline = arms["guard"]["observations"]
    common = arms["shared"]["observations"]
    summaries = {}
    for name in pin["arms"]:
        arm = arms[name]
        archive = arm["observations"]
        require(digest(archive) == arm["sha256"], "projection")
        require(all((not obs["pairs"] if name == "guard" else obs["pairs"] == ref["pairs"])
                    for obs, ref in zip(archive, common, strict=True)), "extraction drift")
        metrics, diagnostics = count(rows, archive, baseline)
        require(digest(metrics) == digest(arm["metrics"]), "metric cells")
        summaries[name] = dict(checked=sum(map(len, metrics.values())), totals=metrics["all"],
                               diagnostics=diagnostics)
    return summaries


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True, indent=2))
