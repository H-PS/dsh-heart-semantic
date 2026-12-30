"""Cross-fitted predicate gate for M2. Process-local research, never a public route."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
import json

from threadpoolctl import threadpool_limits

from baselines.s89_b import lattice
from s90_integrated.schema import utf16_offsets
from scripts.m2_frozen import ROOT, families, freeze, inputs, proposals
from scripts.study_supply93 import digest, fingerprint
from scripts.supply93 import SparseHead, category
from scripts.trigger95 import Triggers


PARENT = ROOT / "reports/s90-final/v3/M2-101-PARENT.json"


def features(text, cue):
    """Binary indicators keep sklearn's decision function cheap at inference."""
    left = ("^" + text[:cue.start])[-2:]
    right = (text[cue.end:] + "$")[:2]
    word = cue.word
    width = str(len(word))
    shapes = "/".join(map(category, word))
    before, after = category(left[-1:]), category(right[:1])
    indicators = [
        "word=" + word, "first=" + word[0], "last=" + word[-1], "kind=" + cue.kind,
        "width=" + width, "shape=" + shapes, "morph=" + cue.kind + ":" + shapes,
        "L=" + left[-1], "R=" + right[0], "LL=" + left, "RR=" + right,
        "ljoin=" + left[-1] + word[0], "rjoin=" + word[-1] + right[0],
        "context=" + before + ":" + after, "left=" + before + width, "right=" + width + after,
        "frame=" + before + ":" + shapes + ":" + after,
        "signals=" + "/".join(cue.signals),
        *("signal=" + s for s in cue.signals),
        *("char=" + c for c in word),
        *("bi=" + word[i:i + 2] for i in range(len(word) - 1)),
    ]
    return dict.fromkeys(indicators, 1)


@dataclass(frozen=True)
class Predicate:
    intercept: float
    weights: dict

    def predicate(self, text, cue):
        return self.intercept + sum(self.weights.get(k, 0.) for k in features(text, cue))

    @classmethod
    def compile(cls, head):
        if head.model.classes_.tolist() != [0, 1]:
            raise ValueError("unexpected predicate classes")
        return cls(float(head.model.intercept_[0]),
                   dict(zip(head.vectorizer.get_feature_names_out().tolist(),
                            head.model.coef_[0].tolist(), strict=True)))


def fit(rows, cut):
    # Rebuild the *fitting* rows at this fold's width. Never import held-family
    # length information indirectly via their own parent pools.
    width = max(len(e["predicate_text"]) for r in rows for e in r["gold"]["events"])
    proposer = Triggers(width, None, None, cut)
    samples, counts, signatures = [], Counter(), []
    for row in rows:
        turns = row["turns"]
        frozen, _ = freeze(turns, proposer)
        signatures.append((row["id"], frozen.signature(turns)))
        gold = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        for i, cues in enumerate(frozen.cues):
            text = turns[i]["text"]
            offsets = utf16_offsets(text)
            for cue in cues:
                p = cue.span(i, offsets)
                label = int(p in gold)
                counts[("pos" if p in frozen.extras else "native") + str(label)] += 1
                samples.append((features(text, cue), label))
    head = SparseHead.fit(samples)
    return Predicate.compile(head), dict(width=width, count=counts, pools=digest(signatures),
                                         fingerprint=fingerprint(head), train=digest(rows))


def crossfit(train, cut):
    grouped, fits = {}, []
    for held, rows in families(train):
        model, stats = fit(rows, cut)
        grouped.update(dict.fromkeys(held, model))
        fits.append(dict(held=sorted(held), **stats))
    full, stats = fit(train, cut)
    fits.append(dict(held=[], **stats))
    return grouped, full, fits


def locked(rows, choose, expected):
    frozen, originals, signatures = {}, [], []
    for row in rows:
        key, turns = row["id"], row["turns"]
        if key in frozen:
            raise ValueError("duplicate scene")
        pool, result = freeze(turns, choose(row))
        frozen[key] = pool
        originals.append(result)
        signatures.append((key, row["family"], pool.signature(turns)))
    if digest(signatures) != expected["frozen"] or digest(originals) != expected["predictions"]:
        raise ValueError("M2 parent drift")
    return frozen, originals


def chart(turns, frozen, model):
    """Score reachability before constructing or fitting any frames."""
    frozen.signature(turns)
    below, path = set(), set()
    for i, cues in enumerate(frozen.cues):
        text = turns[i]["text"]
        offsets = utf16_offsets(text)
        below.update(c.span(i, offsets) for c in cues if model.predicate(text, c) < -1)
        for _, option in lattice.paths(text, cues, model, width=4):
            path.update(c.span(i, offsets) for c in option)
    if path & below:
        raise ValueError("predicate below floor admitted")
    return below, path


def audit(rows, pools, choose):
    by_family = defaultdict(Counter)
    charts = []
    for row in rows:
        pool = pools[row["id"]]
        below, path = chart(row["turns"], pool, choose(row))
        charts.append((row["id"], sorted(below), sorted(path)))
        gold = {tuple(e["predicate"]) for e in row["gold"]["events"]}
        new = pool.extras
        for label, spans in (("extra", new), ("below", new & below), ("chart", new & path),
                             ("pruned", new - below - path), ("native_chart", path - new)):
            by_family[row["family"]].update({label: len(spans), label + "_hit": len(gold & spans)})
    counts = Counter()
    for values in by_family.values():
        counts.update(values)
    return dict(counts=counts, by_family=dict(by_family), charts=digest(charts))


def prepare(train, dev, cut):
    reference = json.loads(PARENT.read_text())
    if reference["inputs"] != dict(train=digest(train), dev=digest(dev)):
        raise ValueError("input drift")
    grouped, full = proposals(train, cut)
    train_pool, train_parent = locked(train, lambda r: grouped[r["family"]], reference["train_oof"])
    dev_pool, dev_parent = locked(dev, lambda r: full, reference["dev"])
    return train_pool, train_parent, dev_pool, dev_parent


def run():
    from jieba.posseg import cut
    train, dev, _ = inputs()
    train_pool, _, dev_pool, _ = prepare(train, dev, cut)
    with threadpool_limits(limits=1):
        grouped, model, fits = crossfit(train, cut)
    oof = audit(train, train_pool, lambda r: grouped[r["family"]])
    test = audit(dev, dev_pool, lambda r: model)
    return dict(schema="m2-101.chart.v1", fits=fits, train_oof=oof, dev=test,
                allow_frame_fit=test["counts"]["chart_hit"] > 0,
                parent=digest(json.loads(PARENT.read_text())), generation_calls=0,
                jieba=version("jieba"), sklearn=version("scikit-learn"))


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, sort_keys=True, indent=2))
