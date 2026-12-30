"""Reproduce the public dev comparison and locate predicate losses offline."""
import argparse
from collections import Counter
from functools import partial
import json

from baselines.s89_b import lattice
from baselines.s89_b.ranker import Ranker
from s90_integrated.schema import utf16_offsets
from s90_lanes.eval import run
from s90_lanes.eval.api import score_all
from s90_lanes.eval.dataset import read_rows
from s90_lanes.eval.worker import project

from .boundary import propose, propose_boundary
from .boundary_predictor import _decode, _search_cues


def predicate_stages(turns, output, proposer):
    """Verify the projected search and return the last stage of each cue."""
    trace = []
    replay = _decode(turns, proposer, "boundary-replay", trace=trace,
                     integrated=proposer is propose_boundary)
    if project(replay) != output:
        raise ValueError("proposal replay diverged from evaluated output")

    selected = {tuple(e["predicate"]) for e in output["events"]}
    stages = {}
    ranker = Ranker.load()
    for index, (turn, cues) in enumerate(zip(turns, trace, strict=True)):
        text = turn["text"]
        offsets = utf16_offsets(text)
        searchable = _search_cues(cues)
        finalists = {c for _, path in lattice.paths(text, searchable, ranker) for c in path}
        for cue in cues:
            key = cue.span(index, offsets)
            if key in selected:
                stages[key] = "selected"
            elif "reply_only" in cue.signals:
                # The source was tentative. This cue never faced B's gate.
                stages[key] = "reply_only"
            elif cue in finalists:
                stages[key] = "path_or_frame"
            # In isolation there is room for both the empty and the one-cue
            # path. This distinguishes pruning from the frozen admission gate.
            elif any(path for _, path in lattice.paths(text, [cue], ranker)):
                stages[key] = "pruned"
            else:
                stages[key] = "cut"
    return stages


def gold_stages(rows, outputs, proposer):
    """Align the replay to exact gold positions only after inference."""
    for row, output in zip(rows, outputs, strict=True):
        stages = predicate_stages(row["turns"], output, proposer)
        for event in row["gold"]["events"]:
            yield stages.get(tuple(event["predicate"]), "missing")


def _research_dev():
    """Adapt the public research dialogues to the same offline scorer."""
    from s90_lanes.research.core import load_records, materialize_gold

    return [dict(id=row["id"], turns=row["turns"], gold=dict(events=materialize_gold(row)))
            for row in load_records()]


def _false_positives(outputs, metrics):
    """Count distinct spans within each dialogue, matching score_all."""
    offered = sum(len({tuple(c["predicate"]) for c in result["candidates"]}) for result in outputs)
    return dict(candidates=offered - metrics["predicate_candidates_hit"],
                events=metrics["predicate_predicted"] - metrics["predicate_hit"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-dev", action="store_true", help="use the public research dev set")
    research = parser.parse_args().research_dev
    rows = _research_dev() if research else read_rows("dev")
    module = "s90_lanes.predicate.boundary_predictor:"
    arms = {
        "external_b": (run.DECODER, "external_b", partial(lattice.propose, explore=True)),
        "wide": (module + "predict_wide", None, partial(propose, compact=False)),
        "compact": (module + "predict", None, propose),
        "interior": (module + "predict_interior", None, partial(propose, interior=True)),
        "integrated": ("s90_lanes.predicate:decode_boundary", None, propose_boundary),
    }
    reference = None
    for name, (predictor, route, proposer) in arms.items():
        response = run.infer(rows, predictor, route)
        if response["status"] != "RUN":
            raise RuntimeError(f"{name} unavailable")
        outputs = response["outputs"]
        metrics = score_all(rows, outputs)
        stages = list(gold_stages(rows, outputs, proposer))
        counts = Counter(missing=0, cut=0, pruned=0, path_or_frame=0, selected=0)
        counts.update(stages)
        if name == "external_b":
            reference = stages
        changes = Counter(f"{before}->{after}" for before, after in zip(reference, stages, strict=True))
        print(json.dumps(dict(arm=name, dataset="research-dev" if research else "dev",
                              predicates=counts, transitions=changes, metrics=metrics,
                              false_positives=_false_positives(outputs, metrics),
                              performance=response["performance"],
                              model_bytes=run.MODEL_B.stat().st_size), ensure_ascii=False))


if __name__ == "__main__":
    main()
