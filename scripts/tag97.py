"""Train-only structured trigger proposals. Internal positions index codepoints."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from baselines.s89_b.lattice import Cue
from s90_integrated.schema import utf16_offsets
from scripts.supply93 import SparseHead, category, ngrams
from scripts.trigger95 import align, features

PATHS = 4  # Same number of paths offered to decode_path as the B lattice.


def examples(rows):
    for row in rows:
        positions = [[] for _ in row["turns"]]
        for event in row["gold"]["events"]:
            turn, start, end = event["predicate"]
            positions[turn].append((start, end))
        for turn, spans in zip(row["turns"], positions, strict=True):
            text = turn["text"]
            index = {off: i for i, off in enumerate(utf16_offsets(text))}
            bounds = sorted((index[a], index[b]) for a, b in spans)
            labels = ["O"] * len(text)
            for left, right in bounds:
                if left >= right or any(y != "O" for y in labels[left:right]):
                    raise ValueError("overlapping or empty training predicates")
                labels[left:right] = ["B"] + ["I"] * (right - left - 1)
            yield text, bounds, labels


def observations(text, cut):
    """ASCII features survive CRFsuite's text weight export without escaping."""
    channels = [("c", [f"{ord(c):x}" for c in text]), ("s", [category(c) for c in text])]
    if cut:
        edges, tags = align(text, cut)
        boundary = ["I"] * len(text)
        for a, b in edges:
            boundary[a] = "S" if a+1 == b else "B"
            if a+1 < b:
                boundary[b-1] = "E"
        channels.extend((("p", tags), ("b", boundary)))
    out = []
    for i in range(len(text)):
        obs = ["bias"]
        for name, values in channels:
            block = [values[j] if 0 <= j < len(values) else ("^" if j < 0 else "$")
                     for j in range(i-2, i+3)]
            obs.extend(f"{name}{k}={v}" for k, v in enumerate(block))
            obs.extend(f"{name}{k}pair={block[k]}/{block[k+1]}" for k in (1, 2))
        out.append(obs)
    return out


def _best(paths):
    return sorted(paths, key=lambda pair: (-pair[0], pair[1]))[:PATHS]


def chain_paths(sequence, state, transitions):
    """Exact k-best Viterbi under the BIO grammar, allowing adjacent B."""
    frontier = {"^": [(0., ())]}
    for i, obs in enumerate(sequence):
        current = {}
        for label in ("B", "I", "O"):
            score = sum(state.get((feature, label), 0.) for feature in obs)
            options = []
            for previous, paths in frontier.items():
                if label == "I" and previous not in ("B", "I"):
                    continue
                step = score + transitions.get((previous, label), 0.)
                for value, path in paths:
                    if label == "B":
                        path = path + ((i, i + 1),)
                    elif label == "I":
                        path = path[:-1] + ((path[-1][0], i + 1),)
                    options.append((value + step, path))
            current[label] = _best(options)
        frontier = current
    return _best(pair for paths in frontier.values() for pair in paths)


def interval_paths(length, scores):
    """Best non-overlapping span paths. Skipping a codepoint contributes zero."""
    ends = [[] for _ in range(length + 1)]
    for (left, right), score in scores.items():
        if not 0 <= left < right <= length:
            raise ValueError("invalid interval")
        ends[right].append((left, score))
    chart = [[(0., ())]]
    for end in range(1, length + 1):
        options = list(chart[-1])
        for left, score in ends[end]:
            options.extend((value + score, path + ((left, end),)) for value, path in chart[left])
        chart.append(_best(options))
    return chart[-1]


@dataclass
class Chain:
    state: dict
    transitions: dict
    cut: object
    model_info: dict

    @classmethod
    def fit(cls, rows, cut=None):
        import pycrfsuite
        trainer = pycrfsuite.Trainer(verbose=False)
        for text, _, labels in examples(rows):
            trainer.append(observations(text, cut), labels)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "chain.crfsuite"
            trainer.train(str(path))
            tagger = pycrfsuite.Tagger()
            tagger.open(str(path))
            info = tagger.info()
            raw = path.read_bytes()
            tagger.close()
        if set(info.labels) != {"B", "I", "O"}:
            raise ValueError("training fold lacks a BIO class")
        return cls(info.state_features, info.transitions, cut,
                   dict(sha256=sha256(raw).hexdigest(), bytes=len(raw),
                        states=len(info.state_features), transitions=len(info.transitions)))

    def paths(self, text):
        return chain_paths(observations(text, self.cut), self.state, self.transitions)


@dataclass
class Intervals:
    width: int
    head: SparseHead
    cut: object

    @classmethod
    def fit(cls, rows, cut):
        sentences = list(examples(rows))
        width = max(b - a for _, spans, _ in sentences for a, b in spans)
        samples = []
        for text, spans, _ in sentences:
            aligned = align(text, cut)
            for bounds in ngrams(text, width):
                samples.append((features(text, bounds, aligned), int(bounds in spans)))
        return cls(width, SparseHead.fit(samples), cut)

    def paths(self, text):
        aligned = align(text, self.cut)
        spans = list(ngrams(text, self.width))
        matrix = self.head.vectorizer.transform([features(text, span, aligned) for span in spans])
        if self.head.model.classes_.tolist() != [0, 1]:
            raise ValueError("unexpected foreground class")
        logits = self.head.model.decision_function(matrix)
        return interval_paths(len(text), dict(zip(spans, map(float, logits), strict=True)))


def chart(text, existing, model, arm):
    """Retain original cues where available. New bounds carry no lexicon privilege."""
    known = {(cue.start, cue.end): cue for cue in existing}
    paths = model.paths(text)
    offered = {}
    for _, path in paths:
        for a, b in path:
            if (a, b) not in offered:
                offered[a, b] = known.get((a, b)) or Cue(a, b, text[a:b], "open", ("tag97:" + arm,))
    if len(offered) > 40:
        raise ValueError("predicted path union exceeds original proposal bound")
    return (sorted(offered.values(), key=lambda c: (c.end, c.start)),
            [(score, tuple(offered[span] for span in path)) for score, path in paths])
