"""Read-only subject competition diagnostics on public MODAL65 and dev.

Never produce a writable frame or change the archived answers. Only the first
arm is an intentionally permissive thought experiment. All others reuse the
existing link solver, its scores and the complete set of competing edges.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import resource
import time

from scripts import probe_modal65 as probe
from s90_lanes.argument import link
from s90_lanes.eval.dataset import read_rows
from s90_lanes.integration.api import analyze_dialogue
from s90_lanes.joint import api as joint, scope, modality


ARMS = ("ignore", "fixed", "reselect", "guard")
ARCHIVE = "d20b0c3f82b2b891b31f9a2368e5dc56e8a84a6de6d3c28d3262480175a1b572"
DEVELOPMENT = "13f85a5a5b62655dd0d240a0d3023ab8c291a2b1f6a2bd04670875bec2bb74a2"
PRIOR = "27a30964e0140f052d3f2e97a927cb7a204b4340e2c6d019c0de2e7718e0a1f3"
REPORT = Path(__file__).resolve().parents[1] / "reports/s90-final/v3/UNRESOLVED67.json"


def key(a):
    return a["role"], tuple(a["span"])


def eligible_for_probe(e):
    return (e["unresolved"] is True and not e["memory_eligible"] and e["status"] == "unknown"
            and e["factuality"] == e["attribution"]["claim_factuality"] == "asserted"
            and e["source"] == e["attribution"]["claim_source"] == "speaker"
            and e["attribution"]["reason"] == "speaker_assertion"
            and not any(e.get(k) for k in ("quoted", "negated", "hypothetical",
                                           "revision_provenance", "source_span"))
            and not e["attribution"]["cues"].get("modality"))


def clause(text, predicate):
    """Hard punctuation cuts in the original UTF-16 coordinates."""
    raw = text.encode("utf-16-le")
    _, start, end = predicate
    before = raw[:2*start].decode("utf-16-le")
    after = raw[2*end:].decode("utf-16-le")
    left = max((before.rfind(c) for c in joint._CLAUSE_PUNCTUATION)) + 1
    right = min((i for i, c in enumerate(after) if c in joint._CLAUSE_PUNCTUATION),
                default=len(after))
    return probe.units(before[:left]), end + probe.units(after[:right])


def inspect_frame(turns, event, options, candidate, conflicts, arm):
    """Return a diagnostic set of links only. The caller never sees a claim."""
    if arm not in ARMS:
        raise ValueError("unknown experiment")
    p = event["predicate"]
    t = p[0]
    if not eligible_for_probe(event):
        return None
    chosen = frozenset(map(key, event["arguments"]))
    if arm == "ignore":
        return chosen
    if (not conflicts or not set(conflicts) <= link._SUBJECT
            or any(s[0] != t for _, s in chosen)):
        return None
    # An inline repair can filter the actual decoder pool. A reconstruction
    # from the exported pool is usable only if it gives the same decision.
    original, _, ties = link.select_links(candidate, options)
    if frozenset(map(key, original)) != chosen or set(ties) != set(conflicts):
        return None
    text = turns[t]["text"]
    left, right = clause(text, p)
    if arm == "guard":
        if any(pat.search(text) for pat in (scope._MARK, scope._REPORT, scope._RECORD,
                                           scope._INTERROGATIVE, scope._CONDITION,
                                           scope._NEGATION, modality._CUE)):
            return None
        if any(not left <= s[1] < s[2] <= right for r, s in chosen if r not in link._SUBJECT):
            return None
        if probe.surface((text,), (0, left, right)).count("我") != 1:
            return None
    remove, local = set(), set()
    for a in options:
        s = a["span"]
        if a["confidence"] <= .5 or a["role"] not in link._SUBJECT:
            continue
        if (s[0] != t or s[2] > p[1]
                or joint._span_text(turns, s) != "我"):
            return None
        if s[2] <= left:
            remove.add(key(a))
        elif s[1] >= left and joint._personal_subject(turns, p, s, False):
            local.add(key(a))
        else:
            return None
    if not remove or len(local) != 1:
        return None
    if arm == "fixed" and not local <= chosen:
        return None
    kept = [a for a in options if key(a) not in remove]
    selected, rejected, ties = link.select_links(candidate, kept)
    result = frozenset(map(key, selected))
    if (ties or not local <= result or result - local != chosen - local - remove
            or any(s[0] != t for _, s in result)):
        return None
    # Preserve the original competition penalty, including excluded rivals.
    penalties = rejected + [dict(a, joint_score=a["confidence"]) for a in options if key(a) in remove]
    if joint._frame_confidence(candidate, selected, penalties) < joint.PREDICATE_THRESHOLD:
        return None
    return result


def index(out):
    options = defaultdict(list)
    for a in out["argument_candidates"]:
        options[tuple(a["predicate"])].append(a)
    candidates = {tuple(c["predicate"]): c for c in out["candidates"]}
    conflicts = {tuple(c["predicate"]): c["roles"] for c in out["diagnostics"]["role_conflicts"]}
    events = {tuple(e["predicate"]): e for e in out["events"]}
    if (len(events) != len(out["events"]) or len(candidates) != len(out["candidates"])
            or len(conflicts) != len(out["diagnostics"]["role_conflicts"])
            or not conflicts.keys() <= events.keys() <= candidates.keys()
            or not options.keys() <= candidates.keys()
            or any(len(set(map(key, args))) != len(args) for args in options.values())):
        raise ValueError("ambiguous or unbound frame")
    return events, options, candidates, conflicts


def project(turns, frame, arm):
    if arm not in ARMS:
        raise ValueError("unknown experiment")
    events, options, candidates, conflicts = frame
    picks = {}
    for p, e in events.items():
        choice = inspect_frame(turns, e, options.get(p, ()), candidates[p], conflicts.get(p), arm)
        if choice is not None:
            picks[p] = choice
    return picks


def diagnose(rows, archive, run):
    counts, reasons = Counter(), Counter()
    arms = {a: Counter() for a in ARMS}
    affected = {a: [] for a in ARMS}
    for j, (row, frozen) in enumerate(zip(rows, archive, strict=True)):
        turns = row.turns()
        out, (events, _, _, conflicts), arms_out = run(turns)
        if (turns != row.turns() or probe.digest(probe.project(row, out, 1)) != probe.digest(frozen)):
            raise ValueError("public baseline drift")
        targets = {t.span for t in row.targets}
        for arm, changes in arms_out.items():
            arms[arm]["unmarked"] += len(changes.keys() - targets)
        for target, obs in zip(row.targets, probe.observe(row, out, 1), strict=True):
            p = target.span
            group = "positive" if target.fact else "negative"
            counts[group + "/" + obs.state] += 1
            if obs.state != "uncertain":
                continue
            e = events[p]
            history = any(a["span"][0] < p[0] for a in e["arguments"])
            roles = set(conflicts.get(p, ()))
            reason = e["attribution"]["reason"]
            reasons[group + "/" + reason] += 1
            counts[group + "/conflict_%d/history_%d" % (bool(roles), history)] += 1
            counts[group + "/conflict_subject_only"] += bool(roles) and roles <= link._SUBJECT
            counts[group + "/uncertain_asserted"] += e["factuality"] == "asserted"
            for arm, changes in arms_out.items():
                if p not in changes:
                    continue
                c = arms[arm]
                c[group] += 1
                c["changed_link"] += changes[p] != frozenset(map(key, e["arguments"]))
                c["turns_" + str(len(turns))] += 1
                affected[arm].append([j, list(p)])
    return dict(counts=counts, reasons=reasons, arms=arms, selected=affected)


def dev(rows, run):
    scores = {arm: Counter() for arm in ARMS}
    base = Counter()
    for row in rows:
        turns = row["turns"]
        _, (events, _, _, _), arms_out = run(turns)
        gold = {tuple(e["predicate"]): e for e in row["gold"]["events"]}
        base["events"] += len(events)
        base["unresolved"] += sum(e["unresolved"] for e in events.values())
        for arm, changes in arms_out.items():
            for p, selected in changes.items():
                c = scores[arm]
                c["attempted"] += 1
                actual = gold.get(p)
                if not actual:
                    c["absent_predicate"] += 1
                    continue
                if (actual["factuality"] != "asserted" or actual["source"] != "speaker"
                        or any(actual[k] for k in ("quoted", "negated", "hypothetical"))):
                    c["unsafe_assertion"] += 1
                    continue
                roles = {(role, tuple(s)) for role, s in actual["roles"].items()}
                c["asserted"] += 1
                c["all_roles_exact"] += selected == roles
                c["memory_label"] += actual["memory_eligible"]
                c["extra_roles"] += len(selected - roles)
                c["missing_roles"] += len(roles - selected)
    return dict(base=base, arms=scores)


def inputs():
    data = json.loads(probe.RESULT.read_bytes())
    if probe.digest(data) != ARCHIVE:
        raise ValueError("unrecognized public observations")
    probe.verify(data, json.loads(probe.PIN.read_bytes()))
    dev_rows = read_rows("dev")
    if probe.digest(dev_rows) != DEVELOPMENT:
        raise ValueError("unrecognized development rows")
    return probe.corpus(), data["runs"][1][0]["answers"], dev_rows


def infer(turns):
    original = probe.digest(turns)
    settings = probe.config(1)
    out = analyze_dialogue(turns, settings)
    if probe.digest(turns) != original or settings != probe.config(1):
        raise ValueError("mutated request")
    probe.check_result(out, 1)
    return out


def experiment():
    rows, archive, dev_rows = inputs()
    times = defaultdict(list)

    def run(turns):
        begin = time.process_time_ns()
        out = infer(turns)
        times["analysis"].append(time.process_time_ns() - begin)
        frame = index(out)
        original = probe.digest((turns, out))
        changes = {}
        for arm in ARMS:
            begin = time.process_time_ns()
            changes[arm] = project(turns, frame, arm)
            times[arm].append(time.process_time_ns() - begin)
        if probe.digest((turns, out)) != original:
            raise ValueError("projection mutated shared input")
        return out, frame, changes

    public = diagnose(rows, archive, run)
    development = dev(dev_rows, run)
    costs = {name: dict(calls=len(samples), cpu_per_s=round(1e9*len(samples)/sum(samples), 2),
                        **probe.percentiles(samples)) for name, samples in times.items()}
    return dict(public=public, dev=development, archive=ARCHIVE, cpu=costs, generated=0,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def verify(current):
    """Retain the original observations, with separate counters on replay."""
    saved = json.loads(REPORT.read_bytes())
    if probe.digest(saved) != PRIOR:
        raise ValueError("unrecognized inherited report")
    counts = saved["public"]["counts"]
    # The original report added unresolved assertions into the asserted
    # state. Independently recover the latter from the frozen target states.
    rows, archive, _ = inputs()
    states = Counter(("positive" if t.fact else "negative") + "/" + obs["state"]
                     for row, frozen in zip(rows, archive, strict=True)
                     for t, obs in zip(row.targets, frozen["targets"], strict=True))
    for group in ("positive", "negative"):
        name = group + "/asserted"
        counts[group + "/uncertain_asserted"] = counts[name] - states[name]
        counts[name] = states[name]
    for key in ("public", "dev", "generated", "archive"):
        if probe.digest(saved[key]) != probe.digest(current[key]):
            raise ValueError("replay disagreement")
    expected = {name: cost["calls"] for name, cost in saved["cpu"].items()}
    if (expected != dict.fromkeys(("analysis", *ARMS), 128)
            or {name: cost["calls"] for name, cost in current["cpu"].items()} != expected):
        raise ValueError("incomplete timing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="compare with the inherited run")
    args = parser.parse_args()
    result = experiment()
    if args.verify:
        verify(result)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False))
