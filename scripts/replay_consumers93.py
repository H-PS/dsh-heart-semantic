"""Development-only, unmodified train/dev turns. No artificial profile or Life supply.

Score current-turn predicate spans as a diagnostic. The dialogue annotations
do not label self-reports, permission or material utility. No training, no
HOLDOUT/CAL option, no output of raw dialogue or of generated prompts.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time_ns

from s90_lanes.affect import LivingSession, PasSession
from s90_lanes.eval.dataset import DATA, read_rows
from scripts.benchmark_pas91 import inspect, legacy_request, train_counter


ARMS = ("revision", "provenance", "pas")
STREAMS = ("life", "personal", "reports")
BUCKETS = ("risk", "first_person", "other_subject", "uncertain", "unmatched")


def bucket(event):
    if not event:
        return "unmatched"
    if (event["quoted"] or event["negated"] or event["hypothetical"]
            or event["factuality"] != "asserted" or event["source"] != "speaker"):
        return "risk"
    subjects = {event["role_text"][role] for role in ("actor", "experiencer") if role in event["roles"]}
    if subjects == {"我"}:
        return "first_person"
    if subjects:
        return "other_subject"
    return "uncertain"


def observe(turns, arm, count):
    """Only turn text, verified synthetic speaker bindings and ordering enter the decoder."""
    options = dict(scope="train-dev-replay", self_speaker="A", agent="local", zone="UTC")
    if arm == "pas":
        session = PasSession(**options, tokenizer="pas91-bpe", count_tokens=count, budget_tokens=512)
    elif arm in ("revision", "provenance"):
        session = LivingSession(**options, modal_policy="clausal", ancestor_policy=arm)
    else:
        raise ValueError("unknown consumer")
    results, journal = [], []
    for i, turn in enumerate(turns):
        journal.append(dict(turn, scope=options["scope"], version=1, id=str(i), allow_context=True))
        kwargs = {"profiles": []} if arm == "pas" else {}
        out = session.begin(journal, activities=[], now_utc=100+i, **kwargs)
        if turn["speaker"] != "A":
            if out is not None:
                raise ValueError("peer initiated a projection")
            continue
        if (not out or not out["healthy"] or not out["authorized"] or out["errors"]
                or out["pas"]["current"]["text"] != turn["text"]):
            raise ValueError("invalid current projection")
        raw = out["pas"]["packet"]["request_json"] if arm == "pas" else legacy_request(out)
        measured = inspect(out, journal, raw, count)
        views = out["consumer_views"]
        streams = {"life": views["life"]["events"], "personal": views["core"]["personal_evidence"],
                   "reports": views["emotion"]["self_reports"]}
        current = {}
        for key, items in streams.items():
            spans = set()
            for item in items:
                span = tuple(item["predicate"])
                slot = span[0]
                ref = out["sources"][slot]
                if ref != dict(id=str(slot), speaker="A", version=1) or turns[slot]["speaker"] != "A":
                    raise ValueError("foreign or misbound predicate")
                if slot == i:
                    spans.add(span)
            current[key] = sorted(spans)
        if any(t >= i or turns[t]["speaker"] != "A" for t in measured["turns"]):
            raise ValueError("foreign or nonhistorical material")
        results.append(dict(turn=i, current=current, history=measured["turns"], tokens=measured["tokens"],
                            digest=measured["sha256"]))
    return results


def tally(events, results):
    available = {row["turn"] for row in results}
    gold = {tuple(e["predicate"]): e for e in events if e["predicate"][0] in available}
    counts = Counter(own_turns=len(results), history_opportunities=max(0, len(results)-1),
                     tokens=sum(r["tokens"] for r in results), history=sum(len(r["history"]) for r in results))
    for kind in BUCKETS:
        counts["gold_" + kind] = sum(bucket(e) == kind for e in gold.values())
        for stream in STREAMS:
            counts[stream + "_" + kind] = 0
    for row in results:
        for stream, spans in row["current"].items():
            for span in spans:
                counts[stream + "_" + bucket(gold.get(span))] += 1
    return counts


def measure(split, count):
    if split not in ("train", "dev"):
        raise ValueError("development splits only")
    rows = read_rows(split)
    totals, families, signatures = {a: Counter() for a in ARMS}, defaultdict(dict), []
    for row in rows:
        streams = {arm: observe(row["turns"], arm, count) for arm in ARMS}
        if any([r["turn"] for r in result] != [r["turn"] for r in streams["revision"]]
               for result in streams.values()):
            raise ValueError("incomparable own-turn projections")
        family = families[row["family"]]
        for arm, result in streams.items():
            scores = tally(row["gold"]["events"], result)
            totals[arm].update(scores)
            family.setdefault(arm, Counter()).update(scores)
            signatures.append((row["id"], arm, result))
        for old, new in (("revision", "provenance"), ("provenance", "pas")):
            for before, after in zip(streams[old], streams[new], strict=True):
                deltas = dict(current_changed=before["current"] != after["current"],
                              history_changed=before["history"] != after["history"],
                              packet_changed=before["digest"] != after["digest"])
                totals[new].update(deltas)
                family[new].update(deltas)
    omitted = {key: {arm: {k: v - group[arm][k] for k, v in total.items()}
                     for arm, total in totals.items()} for key, group in families.items()}
    return dict(dialogues=len(rows), turns=sum(len(row["turns"]) for row in rows),
                families=len(families), totals=totals, without_family=omitted,
                data_sha256=sha256((DATA / split / "rows.jsonl").read_bytes()).hexdigest(),
                projection_sha256=sha256(json.dumps(signatures, sort_keys=True).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    counter, tokenizer = train_counter()
    start = process_time_ns()
    report = {split: measure(split, counter) for split in ("train", "dev")}
    report.update(tokenizer=tokenizer, generation_calls=0, cpu_seconds=(process_time_ns() - start)/1e9)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, sort_keys=True, indent=2, ensure_ascii=False)
        f.write("\n")
    for name in ("train", "dev"):
        print(name, report[name]["families"], report[name]["totals"])
