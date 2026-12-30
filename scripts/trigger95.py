"""Experimental open trigger proposals for B. No path, cost or beam overrides."""
from dataclasses import dataclass

from baselines.s89_b import lattice, scope
from s90_integrated.schema import utf16_offsets
from scripts.supply93 import SparseHead, ngrams, span_features

ARMS = ("B", "pos", "char", "tagged", "union")


def align(text, cut):
    edges, tags = {}, []
    for word, tag in cut(text):
        left = len(tags)
        if not word or not tag or not text.startswith(word, left):
            raise ValueError("tagger changed a source boundary")
        tags.extend([tag] * len(word))
        edges[left, len(tags)] = tag
    if len(tags) != len(text):
        raise ValueError("tagger lost a source suffix")
    return edges, tags


def features(text, bounds, aligned=None):
    left, right = bounds
    values = span_features(text, left, right)
    if aligned is not None:
        edges, tags = aligned
        values.update(token=edges.get(bounds, "partial"), tags="/".join(tags[left:right]),
                      prior_tag=tags[left - 1] if left else "^",
                      next_tag=tags[right] if right < len(text) else "$",
                      infix=tags[left][0] + tags[right - 1][0])
    return values


def legal(text, width):
    protected = set()
    for pattern in (lattice.HUMAN, lattice.TIME, scope.REPORT, scope.SWITCH, scope.NEGATION, scope.CONDITION):
        for match in pattern.finditer(text):
            protected.update(range(*match.span()))
    for left, right in ngrams(text, width):
        word = text[left:right]
        if word.isalpha() and not word.isascii() and protected.isdisjoint(range(left, right)):
            yield left, right


@dataclass
class Triggers:
    width: int
    char: SparseHead
    tagged: SparseHead
    cut: object

    @classmethod
    def fit(cls, rows, cut):
        width = max(len(event["predicate_text"]) for row in rows for event in row["gold"]["events"])
        char, tagged = [], []
        for row in rows:
            gold = {tuple(event["predicate"]) for event in row["gold"]["events"]}
            for index, turn in enumerate(row["turns"]):
                text = turn["text"]
                aligned = align(text, cut)
                offsets = utf16_offsets(text)
                for bounds in legal(text, width):
                    left, right = bounds
                    label = "event" if (index, offsets[left], offsets[right]) in gold else "none"
                    char.append((features(text, bounds), label))
                    tagged.append((features(text, bounds, aligned), label))
        return cls(width, SparseHead.fit(char), SparseHead.fit(tagged), cut)

    def supplement(self, text, existing, arm):
        if arm not in ARMS:
            raise ValueError("unknown trigger arm")
        if arm == "B" or len(existing) >= 40:
            return existing
        present = {(cue.start, cue.end) for cue in existing}
        bounds = [span for span in legal(text, self.width) if span not in present]
        if not bounds:
            return existing
        aligned = align(text, self.cut) if arm != "char" else None
        votes = {span: [] for span in bounds}
        if arm in ("pos", "union"):
            for span in bounds:
                if aligned[0].get(span, "").startswith(("v", "a")):
                    votes[span].append("pos")
        for name, classifier in (("char", self.char), ("tagged", self.tagged)):
            if arm not in (name, "union"):
                continue
            tags = aligned if name == "tagged" else None
            scores = classifier.winners([features(text, span, tags) for span in bounds])
            for span, (winner, _) in zip(bounds, scores, strict=True):
                if winner == "event":
                    votes[span].append(name)
        extras = [lattice.Cue(left, right, text[left:right], "open", tuple("trigger95:" + reason for reason in reasons))
                  for (left, right), reasons in votes.items() if reasons]
        return sorted(existing + extras[:40 - len(existing)], key=lambda cue: (cue.end, cue.start))
