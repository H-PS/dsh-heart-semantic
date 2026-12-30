"""Freeze actual TRIGGER95 pos proposals, with no annotations at the inference boundary."""
from dataclasses import dataclass
import json
from pathlib import Path
from unittest.mock import patch

from baselines.s89_b import engine, lattice
from s90_integrated.decoder import decode_dialogue
from s90_integrated.schema import utf16_offsets
from s90_lanes.eval.api import score_all
from scripts.study_sources82 import inputs
from scripts.study_supply93 import digest
from scripts.trigger95 import Triggers

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/s90-final/v3/TRIGGER95.json"


@dataclass(frozen=True)
class Frozen:
    binding: str
    cues: tuple
    extras: frozenset

    def signature(self, turns):
        if digest(turns)["sha256"] != self.binding:
            raise ValueError("frozen dialogue changed")
        rows, extras = [], set()
        for i, (turn, offers) in enumerate(zip(turns, self.cues, strict=True)):
            text = turn["text"]
            offsets = utf16_offsets(text)
            bounds = [(c.end, c.start) for c in offers]
            if len(bounds) > 40 or bounds != sorted(set(bounds)):
                raise ValueError("invalid frozen ordering")
            for c in offers:
                if not 0 <= c.start < c.end <= len(text) or text[c.start:c.end] != c.word:
                    raise ValueError("frozen word changed")
                if c.signals == ("trigger95:pos",):
                    extras.add(c.span(i, offsets))
            rows.append([(c.span(i, offsets), c.kind, c.signals, c.span(i, offsets) in self.extras)
                         for c in offers])
        if extras != self.extras:
            raise ValueError("frozen provenance changed")
        return digest([self.binding, rows])["sha256"]


def freeze(turns, proposer):
    calls, extras = [], set()

    def propose(text, previous=None, explore=False):
        index = len(calls)
        if not explore or text != turns[index]["text"]:
            raise ValueError("unexpected proposal input")
        native = lattice.propose(text, previous, explore=True)
        cues = proposer.supplement(text, native, "pos")
        if (not set(native) <= set(cues) or len(cues) > 40 or
                len({(c.start, c.end) for c in cues}) != len(cues)):
            raise ValueError("invalid frozen pool")
        offsets = utf16_offsets(text)
        extras.update(c.span(index, offsets) for c in set(cues) - set(native))
        calls.append(tuple(cues))
        return cues

    with patch.object(engine, "propose", propose):
        original = decode_dialogue(turns, route="s90-integrated")
    if len(calls) != len(turns) or original["diagnostics"]["route"] != "external_b":
        raise ValueError("incomplete parent")
    return Frozen(digest(turns)["sha256"], tuple(calls), frozenset(extras)), original


def replay(turns, frozen, predicate=None):
    """Only the predicate score function may change in this ablation."""
    frozen.signature(turns)
    charts = []

    def propose(text, previous=None, explore=False):
        if not explore or text != turns[len(charts)]["text"]:
            raise ValueError("unexpected prefix")
        return list(frozen.cues[len(charts)])

    def paths(text, cues, ranker):
        index = len(charts)
        if tuple(cues) != frozen.cues[index]:
            raise ValueError("candidate stream changed")
        chart = lattice.paths(text, cues, ranker if predicate is None else predicate, width=4)
        offsets = utf16_offsets(text)
        charts.append({c.span(index, offsets) for _, path in chart for c in path})
        return chart

    with patch.object(engine, "propose", propose), patch.object(engine, "paths", paths):
        output = decode_dialogue(turns, route="s90-integrated")
    if len(charts) != len(turns) or output["diagnostics"]["route"] != "external_b":
        raise ValueError("incomplete replay")
    return output, set().union(*charts)


def families(train):
    groups = sorted({r["family"] for r in train})
    for offset in range(4):
        held = set(groups[offset::4])
        yield held, [r for r in train if r["family"] not in held]


def proposals(train, cut):
    # The pos branch uses the fitted width and tagger, never the two other heads.
    def model(rows):
        width = max(len(e["predicate_text"]) for r in rows for e in r["gold"]["events"])
        return Triggers(width, None, None, cut)
    grouped = {}
    for held, fit in families(train):
        grouped.update(dict.fromkeys(held, model(fit)))
    return grouped, model(train)


def measure(rows, choose):
    results, locked, signatures = [], {}, []
    extra = correct = chart_extra = 0
    for row in rows:
        turns = row["turns"]
        frozen, original = freeze(turns, choose(row))
        output, path = replay(turns, frozen)
        if output != original:
            raise ValueError("parent projection drift")
        gold = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        extra += len(frozen.extras)
        correct += len(frozen.extras & gold)
        chart_extra += len(frozen.extras & path)
        results.append(output)
        signatures.append((row["id"], row["family"], frozen.signature(turns)))
        locked[row["id"]] = frozen
    return locked, dict(samples=len(rows), extra=extra, correct=correct, chart_extra=chart_extra,
                        frozen=digest(signatures), predictions=digest(results), metrics=score_all(rows, results))


def run():
    from jieba.posseg import cut
    train, dev, _ = inputs()
    reference = json.loads(REFERENCE.read_text())
    grouped, model = proposals(train, cut)
    report = dict(schema="m2-101.parent.v1", generation_calls=0, inputs=dict(train=digest(train), dev=digest(dev)))
    if report["inputs"] != reference["inputs"]:
        raise ValueError("TRIGGER95 inputs changed")
    for name, rows, choose in (("train_oof", train, lambda row: grouped[row["family"]]),
                               ("dev", dev, lambda row: model)):
        _, info = measure(rows, choose)
        parent = reference["results"][name]["pos"]
        counts = parent["paired"]["counts"]
        if (info["predictions"] != parent["digest"] or info["metrics"] != parent["metrics"] or
                [info["extra"], info["correct"], info["chart_extra"]] !=
                [counts["extra"], counts["extra_hit"], counts["on_chart"]]):
            raise ValueError("stored TRIGGER95 parent changed")
        report[name] = info
    return report


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, ensure_ascii=False, indent=2))
