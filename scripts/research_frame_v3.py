"""Train/dev only. Run python -B -m scripts.research_frame_v3.

Read the live candidate route once per dialogue. Reconstruct the pre-boost
predicate scores and project alternative frame sets for the frozen scorer.
No patches, model writes, prediction files or changes to the state tracker.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from time import process_time_ns

from s90_lanes.argument import rank
from s90_lanes.argument.api import predict_arguments
from s90_lanes.argument.link import select_links
from s90_lanes.crossturn.api import resolve
from s90_lanes.eval.api import ATTRIBUTES, score_all
from s90_lanes.eval.dataset import fingerprints, read_rows, stats
from s90_lanes.integration.api import _seed_events, analyze_dialogue
from s90_lanes.joint import api as joint
from s90_lanes.joint.aspect import is_adverbial
from s90_lanes.predicate.api import predict_engine_candidates
from s90_lanes.predicate.competition import vectors
from s90_lanes.ranking import coefficients, fit, probability
from s90_lanes.research.spans import select_intervals
from scripts.research_v3 import history_errors


ROOT = Path(__file__).resolve().parents[1]
HEADS = ("score", "shape", "count", "frame")
GRID = tuple(i / 100 for i in range(15, 61, 5))
STAGES = dict.fromkeys(("predicate", "argument", "crossturn", "joint"), "RUN")


def manifest():
    files = """argument/link.py argument/api.py argument/spans.py argument/rank.py
        argument/weights.json role_rank.json competition.json ranking.py joint/api.py
        joint/scope.py joint/aspect.py integration/api.py integration/views.py crossturn/api.py crossturn/controls.py
        predicate/api.py predicate/model.py predicate/features.py predicate/fusion.py
        predicate/competition.py predicate/segments.py segments.json predicate/data/synthetic_dialogues.py research/core.py
        research/spans.py eval/api.py eval/dataset.py eval/data/train/rows.jsonl
        eval/data/dev/rows.jsonl""".split()
    paths = ["s90_lanes/" + name for name in files] + [
        "s90_integrated/schema.py", "baselines/s89_b/lattice.py",
        "scripts/research_v3.py", "scripts/research_frame_v3.py"]
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in paths}


def verify_inputs(initial):
    if manifest() != initial:
        raise RuntimeError("study inputs changed during execution")
    for name, loaded in (("competition", coefficients("competition")),
                         ("role_rank", coefficients("role_rank")),
                         ("segments", coefficients("segments")),
                         ("argument/weights", rank.weights())):
        if json.loads((ROOT / "s90_lanes" / (name + ".json")).read_bytes()) != loaded:
            raise RuntimeError("in-memory weight mismatch: " + name)


def datasets():
    train, dev = read_rows("train"), read_rows("dev")

    def identities(rows):
        return {pair for r in rows for pair in
                (("id", r["id"]), ("family", r["family"]), *fingerprints(r))}
    if identities(train) & identities(dev):
        raise RuntimeError("train/dev overlap")
    return train, dev


def check_route(result):
    d = result["diagnostics"]
    if (d["errors"] or d["missing_modules"] or d["input_mutations"] or d["stages"] != STAGES
            or d["selected"] != "candidate" or d["route_mode"] != "candidate"
            or d["role_decoder"] != "rank:role-v3" or d["predicate_decoder"] != "rank:competition"
            or d["eligibility_scope"] != "speaker_experience"
            or any("rank:role-v3" not in a["evidence"] for a in result["argument_candidates"])):
        raise RuntimeError("degraded or unexpected engine route")


@dataclass
class Frame:
    span: tuple
    prior: float
    active: bool
    event: dict
    chosen: list
    rejected: list
    conflicts: list


@dataclass
class Scene:
    turns: list
    candidates: list
    frames: list
    result: dict


def projection(turns, context, revisions, predicate, chosen, conflicts):
    """Only the fields used by score_all. Reuse the original attribution policy."""
    p = predicate["predicate"]
    fact = joint._factuality(turns, p, context)
    joint._dialogue_policy(turns, p, chosen, fact, revisions.get(tuple(p)))
    if conflicts:
        fact.update(memory_eligible=False, unresolved=True)
    return dict(predicate=p, arguments=chosen, factuality=fact["factuality"],
                status="unknown" if fact["unresolved"] else fact["factuality"],
                memory_eligible=fact["memory_eligible"], source=fact["source"],
                source_span=fact["source_span"],
                **{name: fact["scope"][name] for name in ("negated", "quoted", "hypothetical")})


def signature(result):
    return {tuple(e["predicate"]): (
        sorted((a["role"], tuple(a["span"])) for a in e["arguments"]),
        *(e.get(name) for name in (*ATTRIBUTES, "status", "source_span")))
        for e in result["events"]}


def replay(turns, result):
    check_route(result)
    # Recreate the original seeds, not the boosted scores visible after decode.
    raw = predict_engine_candidates(turns)
    context = resolve(turns, _seed_events(raw, predict_arguments(turns, raw)))
    revisions = joint._revision_index(turns, context)
    predicates, _ = joint._normalise_predicates(turns, raw)
    pool = defaultdict(list)
    for a in result["argument_candidates"]:
        pool[tuple(a["predicate"])].append(a)
    frames, candidates = [], []
    for p, actual in zip(predicates, result["candidates"], strict=True):
        span = tuple(p["predicate"])
        if p["predicate"] != actual["predicate"] or p["evidence"] != actual["evidence"]:
            raise RuntimeError("predicate replay mismatch")
        chosen, rejected, conflicts = select_links(p, pool[span])
        support = joint._frame_confidence(p, chosen, rejected)
        active = (min(p["confidence"], support) >= joint.PREDICATE_THRESHOLD
                  and not is_adverbial(turns, span))
        if abs(actual["confidence"] - (max(p["confidence"], support) if active else p["confidence"])) > 1e-6:
            raise RuntimeError("predicate boost mismatch")
        event = projection(turns, context, revisions, p, chosen, conflicts)
        frames.append(Frame(span, p["confidence"], active, event, chosen, rejected, conflicts))
        candidates.append(dict(span=p["predicate"], score=p["confidence"],
                               kind=p["kind"], evidence=p["evidence"]))
    scene = Scene(turns, candidates, frames, result)
    if signature(project(scene, {f.span for f in frames if f.active})) != signature(result):
        raise RuntimeError("frame projection disagrees with engine")
    return scene


def project(scene, spans):
    events = [f.event for f in scene.frames if f.span in spans]
    triples = [a for event in events for a in event["arguments"]]
    if len(events) != len(spans):
        raise ValueError("invalid selected spans")
    return dict(events=events, triples=triples, candidates=scene.result["candidates"],
                argument_candidates=scene.result["argument_candidates"])


def features(scene, head):
    if head not in HEADS:
        raise ValueError("unknown frame head")
    if head == "score":
        return [{"seed": f.prior} for f in scene.frames]
    rows = list(vectors(scene.turns, scene.candidates))
    for x, f in zip(rows, scene.frames, strict=True):
        if head == "shape":
            continue
        n = len(f.chosen)
        x["slots:" + str(min(n, 3))] = 1
        if head == "count":
            continue
        x["sparse_prior"] = f.prior * (n < 2)
        x["conflicts"] = len(f.conflicts)
        x["above_null"] = sum(a["confidence"] > .5 for a in f.rejected)
        for scope, historical in (("local", False), ("history", True)):
            group = [a for a in f.chosen if (a["span"][0] < f.span[0]) == historical]
            strengths = [a["confidence"] for a in group]
            x[scope + ":n"] = len(group)
            x[scope + ":mass"] = sum(v - .5 for v in strengths)
            x[scope + ":best"] = max(strengths, default=0.)
            x[scope + ":rival"] = max((a["confidence"] for a in f.rejected
                                       if (a["span"][0] < f.span[0]) == historical), default=0.)
            for a in group:
                role = scope + ":" + a["role"]
                x[role + ":selected"] = 1
                x[role + ":margin"] = a["confidence"] - max(
                    (b["confidence"] for b in f.rejected if a["role"] == b["role"]), default=.5)
    return rows


def choose(scene, scores, threshold, *, prune=False):
    if prune:
        return {f.span for f, s in zip(scene.frames, scores, strict=True)
                if f.active and s > threshold}
    proposals = [dict(predicate=frame.span, confidence=score)
                 for frame, score in zip(scene.frames, scores, strict=True)
                 if not is_adverbial(scene.turns, frame.span)]
    return {p["predicate"] for p in select_intervals(proposals, threshold)}


def labels(row, scene):
    correct = {tuple(e["predicate"]) for e in row["gold"]["events"]}
    return [int(f.span in correct) for f in scene.frames]


def fold(row):
    return int.from_bytes(sha256(row["family"].encode()).digest()[:4], "big") % 5


def train_head(rows, scenes, head):
    """Cross-fit the new head by train family. Frozen upstream models are shared."""
    X = [features(s, head) for s in scenes]
    Y = [labels(r, s) for r, s in zip(rows, scenes, strict=True)]
    folds = [fold(r) for r in rows]
    if len(set(folds)) < 2:
        raise ValueError("at least two family folds required")

    def learn(held):
        indices = [i for i, k in enumerate(folds) if k != held]
        return fit([x for i in indices for x in X[i]], [y for i in indices for y in Y[i]],
                   positive_cost=1.)

    out = [None] * len(rows)
    for k in sorted(set(folds)):
        model = learn(k)
        for i, label in enumerate(folds):
            if label == k:
                out[i] = [probability(model, x) for x in X[i]]
    curve = {}
    for threshold in GRID:
        preds = [project(s, choose(s, scores, threshold)) for s, scores in zip(scenes, out, strict=True)]
        curve[threshold] = score_all(rows, preds)["role_f1"]
    cutoff = max(GRID, key=lambda t: (curve[t], t))
    return learn(None), cutoff, curve


def collect(rows):
    scenes, durations = [], []
    for row in rows:
        turns = row["turns"]
        start = process_time_ns()
        result = analyze_dialogue(turns, {"mode": "candidate"})
        durations.append(process_time_ns() - start)
        scenes.append(replay(turns, result))
    return scenes, durations


def summarize(rows, results, durations, reference=None):
    metrics = score_all(rows, results)
    groups = defaultdict(list)
    false_eligible = 0
    for row, result in zip(rows, results, strict=True):
        groups[row["family"]].append((row, result))
        allowed = {tuple(event["predicate"]) for event in row["gold"]["events"] if event["memory_eligible"]}
        false_eligible += sum(event["memory_eligible"] and tuple(event["predicate"]) not in allowed
                              for event in result["events"])
    family = {name: score_all(*zip(*pairs))["role_f1"] for name, pairs in groups.items()}
    reference = reference or family
    ordered = sorted(durations)
    summary = {field: metrics[field] for field in (
        "role_hit", "role_predicted", "role_f1", "role_misses", "predicate_hit", "predicate_predicted",
        "argument_oracle_hit", "historical_role_hit", "historical_role_predicted", "refusal_rate",
        "negative_accuracy", "strict_complete_event_accuracy", "complete_event_accuracy",
        "source_accuracy", "factuality_accuracy", "negated_f1", "quoted_f1", "hypothetical_f1")}
    summary.update(history=history_errors(rows, results), false_eligible=false_eligible,
                   domain_f1={name: values["role_f1"] for name, values in metrics["by_domain"].items()},
                   up=sum(value > reference[name] for name, value in family.items()),
                   down=sum(value < reference[name] for name, value in family.items()),
                   cpu_ms=[round(ordered[ceil(len(ordered) * pct / 100) - 1] / 1e6, 4)
                           for pct in (50, 95, 99)])
    return summary, family


def peak_rss_kib():
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak // 1024 if sys.platform == "darwin" else peak


def compare():
    initial = manifest()
    verify_inputs(initial)
    train, dev = datasets()
    training, _ = collect(train)
    scenes, durations = collect(dev)
    baseline, reference = summarize(dev, [scene.result for scene in scenes], durations)
    trials = {}
    for head in HEADS:
        start = process_time_ns()
        model, threshold, curve = train_head(train, training, head)
        trial = dict(cutoff=threshold, train_curve=curve, fit_and_score_ms=round((process_time_ns() - start) / 1e6, 3))
        for prune in (False, True):
            predictions, durations = [], []
            for scene in scenes:
                start = process_time_ns()
                scores = [probability(model, vector) for vector in features(scene, head)]
                selected = choose(scene, scores, threshold, prune=prune)
                durations.append(process_time_ns() - start)
                predictions.append(project(scene, selected))
            trial["prune" if prune else "replace"], _ = summarize(dev, predictions, durations, reference)
        trials[head] = trial
    verify_inputs(initial)
    return dict(input_sha256=initial, train=stats(train), dev=stats(dev), baseline=baseline, trials=trials,
                peak_rss_kib=peak_rss_kib(),
                cpu_scope="baseline: candidate engine; trials: incremental frame scoring and selection only")


if __name__ == "__main__":
    print(json.dumps(compare(), ensure_ascii=False, indent=2, sort_keys=True))
