"""Paired, open controls and dev replay for two public polarity configurations."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import process_time_ns

from scripts import probe_negation59 as probe, study_neg60
from s90_integrated.schema import validate_result, utf16_length
from s90_lanes.integration.api import analyze_dialogue


def speech_rows():
    # A denial and an absence of a denial have different polarities.
    # Neither establishes a personal experience. Preserve independent speech.
    cases = {
        "unknown": ("我没否认我买了花。", "我不否认我喜欢木雕。", "我没有否认我买过冰茶。",
                    "我从未否认过我喜欢茶。", "他没否认我喝了茶。", "他问我是否否认我喝过茶。",
                    "我不能否认我喝了茶。", "🍀我没否认我寄过信。"),
        "not_asserted": ("我否认过我买了花。", "她否认了我喝了茶。"),
        "asserted": ("我没有否认。后来我买了书。", "我没否认，我买了花。", "我喜欢木雕。", "🎐我喝了茶。"),
    }
    for expected, lines in cases.items():
        for i, text in enumerate(lines):
            verb, = [v for v in ("买", "喜欢", "喝", "寄") if v in text]
            start = utf16_length(text[:text.index(verb)])
            yield dict(group=expected, name=f"{expected}-{i}", negated=expected == "not_asserted",
                       turns=[dict(text=text, speaker="user")], predicate=[0, start, start+utf16_length(verb)])


def speech_scores(rows, results):
    checks = Counter()
    for row, result in zip(rows, results, strict=True):
        target = next((e for e in result["events"] if e["predicate"] == row["predicate"]), None)
        risky = row["group"] != "asserted"
        life = target in result["consumer_views"]["life"]["events"]
        checks.update(risks=int(risky), missing=int(target is None),
                      exact=int(target is not None and target["factuality"] == row["group"]
                                and target["negated"] == row["negated"]),
                      risk_writable=int(risky and bool(target and target["memory_eligible"])),
                      risk_life=int(risky and life), direct_life=int(not risky and life))
    return checks


def frames(out):
    return Counter(probe.digest(e) for e in out["events"] if e["memory_eligible"])


def compare(rows, name):
    before = probe.digest(rows)
    runs = {"transfer": [], "contrast": []}
    times = {key: [] for key in runs}
    for i, row in enumerate(rows):
        for key in list(runs)[::1 if i % 2 == 0 else -1]:
            enabled = key == "contrast"
            config = dict(probe.BASE, contrastive_negation=enabled)
            start = process_time_ns()
            result = analyze_dialogue(row["turns"], config)
            times[key].append(process_time_ns() - start)
            validate_result(result, row["turns"])
            probe.check_route(result)
            diag = result["diagnostics"]
            if (result["engine_version"] != ("s90-engine/1.15.0" if enabled else "s90-engine/1.14.0")
                    or (diag.get("contrastive_negation", {}).get("status") == "RUN") != enabled
                    or diag["history_transfer"]["policy"] != "postposition"):
                raise ValueError("wrong intervention")
            runs[key].append(result)
    if probe.digest(rows) != before:
        raise ValueError("mutated input")
    stats = dict(inputs=before)
    for key, results in runs.items():
        ns = times[key]
        counts = Counter()
        for old, new in zip(runs["transfer"], results, strict=True):
            for field in ("candidates", "argument_candidates", "triples"):
                if old[field] != new[field]:
                    raise ValueError("non-polarity change")
            counts.update(changed=int(old["events"] != new["events"]),
                          added=(frames(new)-frames(old)).total(), removed=(frames(old)-frames(new)).total())
        stats[key] = dict(counts=counts, events=probe.digest([r["events"] for r in results]),
                          calls=len(ns), cpu_ms=[round(sorted(ns)[ceil(len(ns)*q)-1]/1e6, 4)
                                                 for q in (.5, .95, .99)], per_s=round(len(ns)*1e9/sum(ns), 2))
        if name == "dev":
            scored = probe.score_all(rows, results)
            stats[key]["scores"] = {k: scored[k] for k in (
                "predicate_candidate_recall", "argument_oracle_coverage", "role_f1",
                "historical_role_precision", "historical_role_recall", "strict_complete_event_accuracy",
                "negated_f1", "quoted_f1", "hypothetical_f1", "factuality_accuracy", "source_accuracy")}
        elif name == "speech":
            stats[key]["speech"] = speech_scores(rows, results)
        else:
            detail = probe.inspect(rows, results, runs["transfer"])
            stats[key]["targets"] = detail["total"]
            stats[key]["groups"] = detail["groups"]
    return stats


if __name__ == "__main__":
    report = dict(probe=compare(list(probe.cases()), "probe"), stress=compare(list(study_neg60.stress()), "stress"),
                  speech=compare(list(speech_rows()), "speech"), dev=compare(probe.read_rows("dev"), "dev"),
                  rss_kib=probe.peak_rss_kib(), generated=0,
                  files={f: sha256(Path(f).read_bytes()).hexdigest() for f in
                         ["scripts/contrast61.py", "s90_lanes/joint/contrast.py", "s90_lanes/joint/scope.py",
                          "s90_lanes/joint/api.py", "s90_lanes/integration/api.py"]})
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
