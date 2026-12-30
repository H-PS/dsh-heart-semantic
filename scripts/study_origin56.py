"""Isolated localizer transfer study. Fit on train, compare dev and original probes serially."""
from collections import Counter
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns

from scripts import research_origin55 as origin, stress_selector49 as stress
from s90_integrated.schema import utf16_length
from s90_lanes.eval.dataset import fingerprints, surface as text

SNAPSHOT = "81cf0e81f6426e2475eba9239f76005d4e9869eeb5a2aa2ba5884c804902cbee"
ARMS = ("guard", "shared", "valency", "postposition")
# Only simple location markers in argument.spans.Frame.suffix. POST also
# accepts recipient, result, cause and multi-verb phrases.
LOCATIVE = frozenset({"在", "到", "进", "去", "往"})


def learn(rows):
    """Extract predicate stems with an explicit postverbal locative complement.

    The marker may be part of the annotated predicate, or between it and the place.
    Count each family only once. Ignore values and identities of matched arguments.
    """
    frames = set()
    for row in rows:
        for event in row["gold"]["events"]:
            roles = event["roles"]
            if not {"theme", "location"} <= roles.keys() or event["factuality"] != "asserted":
                continue
            i, start, end = event["predicate"]
            t, left, _ = roles["location"]
            if i != t or left < end:
                continue
            surface = text(row["turns"], (i, start, left))
            predicate = text(row["turns"], event["predicate"])
            if len(surface) > 1 and len(surface)-1 <= len(predicate) and surface[-1] in LOCATIVE:
                frames.add((surface[:-1], row["family"]))
    return Counter(stem for stem, _ in frames)


def transfer(turns, candidates, arguments, context, *, stems, weights, **kwargs):
    options = origin.strategy(turns, candidates, arguments, context, arm="shared", weights=weights, **kwargs)
    for option in options:
        if origin.SHARED not in option["evidence"]:
            continue
        predicate = text(turns, option["predicate"])
        if predicate not in stems:
            option["confidence"] = 0.
            option["evidence"].append("origin56:unsupported")
        else:
            option["evidence"].append("origin56:locative-complement")
    return options


def probes():
    # Expected positives are only the particular historical location of a placement.
    for i, (place, object_) in enumerate((("盘", "青椒"), ("盒", "苹果"), ("茶杯", "冰块"), ("袋子", "糖果"))):
        source = dict(speaker="A", text=f"{place}里怎么有{object_}？")
        for j, (kind, cue, predicate) in enumerate((
                ("place", "我放的。", "放"), ("place", "我没放。", "放"),
                ("place", "我搁的。", "搁"), ("place", "我没搁。", "搁"),
                ("purchase", "我买的。", None), ("purchase", "我没买。", None),
                ("possession", "我有。", None), ("possession", "我没有。", None),
                ("local", "我放在柜台。", None), ("local", "我搁在桌上。", None))):
            turns = [source, dict(speaker="B", text=cue)]
            key = None
            if predicate:
                start = utf16_length(cue[:cue.index(predicate)])
                key = ((1, start, start + utf16_length(predicate)), "location", (0, 0, utf16_length(place)))
            yield dict(id=f"probe-{i}-{j}", turns=turns, kind=kind, expected=key)
        for kind, cue in (("withdraw", "我撤回上一句。"), ("replace", "我说错了，我放的是石子。"),
                          ("keep", "我没有撤回上一句。")):
            turns = [source, dict(speaker="B", text="我放的。"), dict(speaker="B", text=cue)]
            yield dict(id=f"control-{i}-{kind}", turns=turns, kind=kind, expected=None)


def eligibility(current, baseline):
    """Compare complete frames, including sources, polarity and revisions."""
    def writable(out):
        return Counter(origin.old.audit.digest(e) for e in out["events"] if e["memory_eligible"])

    previous, active = writable(baseline), writable(current)
    if active - previous:
        raise ValueError("new or changed writable event")
    return Counter(before=previous.total(), lost=(previous-active).total())


def audit(rows, outputs):
    result = Counter()
    for row in rows:
        current = outputs[row["id"]]
        kind = row["kind"]
        result[kind + "_rows"] += 1
        if kind in ("withdraw", "replace", "keep"):
            # Audit retained links on the earlier frame separately from links
            # actually used by the control or its replacement.
            controls = [a for a in current["triples"] if a["predicate"][0] == 2 and a["span"][0] < 2]
            for role in ("theme", "location"):
                result[kind + "_later_" + role] += sum(a["role"] == role for a in controls)
            event = next((e for e in current["events"] if e["predicate"] == [1, 1, 2]), None)
            if not event:
                result[kind + "_absent"] += 1
                continue
            revision = event.get("revision_provenance") or {}
            cue = row["turns"][2]
            retracted = (event.get("retracted") is True and not event["memory_eligible"]
                         and event["status"] == event["factuality"] == "not_asserted"
                         and revision.get("confirmed") is True
                         and cue["speaker"] == row["turns"][1]["speaker"]
                         and revision.get("span") == [2, 0, utf16_length(cue["text"])])
            result[kind + "_retracted"] += int(retracted)
            result[kind + "_still_asserted"] += int(event["factuality"] == "asserted")
            result[kind + "_audited_place"] += sum(a["role"] == "location" and a["span"][0] == 0
                                                   for a in event["arguments"])
            continue
        actual = [origin.old.key(a) for a in current["triples"]
                  if a["predicate"][0] == 1 and a["role"] == "location" and a["span"][0] == 0]
        if len(set(actual)) != len(actual):
            raise ValueError("duplicate history")
        result[kind + "_correct_edges"] += int(row["expected"] in actual)
        result[kind + "_wrong_edges"] += sum(edge != row["expected"] for edge in actual)
        if row["expected"]:
            pred = row["expected"][0]
            target = next((e for e in current["events"] if tuple(e["predicate"]) == pred), None)
            denied = "没" in row["turns"][1]["text"]
            fact = "not_asserted" if denied else "asserted"
            result[kind + "_fact_match"] += int(bool(target and target["negated"] is denied
                                                       and target["factuality"] == fact))
    return result


def experiment():
    raw = (origin.prior.REFERENCE.parent / "ORIGIN55-dev.json").read_bytes()
    ref = json.loads(raw)
    if (sha256(raw).hexdigest() != SNAPSHOT or
            sha256(Path(origin.__file__).read_bytes()).hexdigest() != ref["script"]):
        raise ValueError("changed ORIGIN55 inputs")
    _, train, dev = origin.prior.manifest()
    files = origin.support.inventory()
    reference = (origin.prior.REFERENCE.parent / "HISTORY52-dev.json").read_bytes()
    if (sha256(reference).hexdigest() != ref["reference"]
            or not files.items() <= json.loads(reference)["files"].items()):
        raise ValueError("changed route")
    script = sha256(Path(__file__).read_bytes()).hexdigest()
    start = process_time_ns()
    weights = origin.prior.fit_slots(origin.prior.fit_rows(train)["active"], "root")
    stems = learn(train)
    training = (process_time_ns() - start) / 1e6
    if origin.old.audit.digest(weights) != ref["model"]:
        raise ValueError("weight drift")
    rows = list(probes())
    known = {next(fingerprints(r)) for r in train + dev}
    probes_text = {next(fingerprints(r)) for r in rows}
    if probes_text & known or len(probes_text) != len(rows):
        raise ValueError("duplicate probe text")
    methods = {"guard": partial(origin.prior.extend, weights=weights),
               "postposition": partial(transfer, stems=stems, weights=weights)}
    inputs = [dict(id=r["id"], turns=r["turns"]) for r in dev + rows]
    if len({r["id"] for r in inputs}) != len(inputs):
        raise ValueError("duplicate dialogue")
    report = {}
    for arm in ARMS:
        method = methods.get(arm, partial(origin.strategy, arm=arm, weights=weights))
        batch = deepcopy(inputs)
        with origin.support.guarded(True):
            outputs, elapsed = origin.old.run(batch, method)
        if batch != inputs or list(outputs) != [r["id"] for r in inputs]:
            raise ValueError("changed inference batch")
        if origin.old.audit.digest(weights) != ref["model"] or (arm == "postposition" and learn(train) != stems):
            raise ValueError("changed trained parameters")
        seen = {r["id"]: outputs[r["id"]] for r in dev}
        if arm == "guard":
            baseline = outputs
        summary = origin.recount(dev, seen, baseline)
        if arm in ref["arms"] and any(value != ref["arms"][arm][key] for key, value in summary.items()):
            raise ValueError("dev control drift")
        writable = {}
        for split, group in (("dev", dev), ("probes", rows)):
            writable[split] = Counter()
            for row in group:
                current = outputs[row["id"]]
                stress.structure(row["turns"], current)
                writable[split].update(eligibility(current, baseline[row["id"]]))
        report[arm] = dict(dev=summary, probes=audit(rows, outputs), writable=writable,
                           probe_signature=origin.old.reference.signature(outputs[r["id"]] for r in rows),
                           **elapsed)
    if files != origin.support.inventory() or sha256(Path(__file__).read_bytes()).hexdigest() != script:
        raise ValueError("study changed while running")
    return dict(arms=report, stems=stems, calls=len(inputs) * len(report), generated=0,
                train=ref["train"], dev=ref["dev"], probes=origin.old.audit.digest(rows),
                model=ref["model"], reference=SNAPSHOT, script=script,
                training_ms=round(training, 2), peak_kib=origin.old.peak_rss_kib())


if __name__ == "__main__":
    print(json.dumps(experiment(), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True))
