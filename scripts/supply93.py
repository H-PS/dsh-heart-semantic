"""Train-only argument supply models. No runtime imports or gold predicates at inference."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random
import re

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from s90_integrated.schema import utf16_offsets
from s90_lanes.argument import link
from s90_lanes.argument.spans import CLASSIFIER, PLACE, PUNCT, THIRD, TIME, animate, predicate_kind
from s90_lanes.predicate.competition import _category


def category(char):
    return "punct" if PUNCT.fullmatch(char) else _category(char)


def bio_labels(text, bounds):
    """Use a single gold chain only for non-overlapping source mentions."""
    labels = ["O"] * len(text)
    for left, right in sorted(bounds):
        if not 0 <= left < right <= len(text):
            raise ValueError("invalid training boundary")
        if any(tag != "O" for tag in labels[left:right]):
            return None
        labels[left:right] = ["B"] + ["I"] * (right - left - 1)
    return labels


def bio_features(text, index, previous, older):
    left, char, right = text[max(0, index - 1):index], text[index], text[index + 1:index + 2]
    shape = category(char)
    return ("bias", "char=" + char, "left=" + left, "right=" + right, "shape=" + shape,
            "prefix=" + left + char, "suffix=" + char + right,
            "context=" + "/".join(map(category, (left, char, right))),
            "previous=" + previous, "two=" + older + previous,
            "join=" + previous + shape, "next=" + previous + category(right),
            "name=" + str(animate(char + right)), "time=" + str(bool(TIME.match(text[index:]))))


def walk(text, weights):
    previous = older = "^"
    for index in range(len(text)):
        features = bio_features(text, index, previous, older)
        legal = ("O", "B", "I") if previous in ("B", "I") else ("O", "B")
        chosen = max(legal, key=lambda label: sum(weights.get((feature, label), 0) for feature in features))
        yield index, chosen, features
        older, previous = previous, chosen


def fit_sequence(sentences):
    """Average post-update weights over all character steps, including correct ones."""
    weights, totals, last = Counter(), Counter(), Counter()
    step = 0
    order = list(sentences)
    random = Random(93)
    for epoch in range(5):
        random.shuffle(order)
        for text, labels in order:
            for index, chosen, features in walk(text, weights):
                truth = labels[index]
                if chosen != truth:
                    for feature in features:
                        for label, amount in ((truth, 1), (chosen, -1)):
                            key = feature, label
                            totals[key] += (step - last[key]) * weights[key]
                            last[key] = step
                            weights[key] += amount
                step += 1
    return {key: (totals[key] + (step - last[key]) * value) / step for key, value in weights.items()}


def sequence_mentions(text, weights):
    start = None
    for index, label, _ in walk(text, weights):
        if label != "I":
            if start is not None:
                yield start, index
            start = index if label == "B" else None
    if start is not None:
        yield start, len(text)


def span_features(text, left, right):
    word = text[left:right]
    before, after = text[max(0, left - 1):left], text[right:right + 1]
    shapes = [category(char) for char in word]
    return dict(width=str(right - left), word=word, first=word[0], last=word[-1],
                before=before, after=after, pair=before + "/" + after,
                left=category(before) + "/" + shapes[0], right=shapes[-1] + "/" + category(after),
                context=category(before) + "/" + category(after), shape="/".join(shapes),
                functions=sum(shape != "content" for shape in shapes),
                punct=int(bool(PUNCT.search(word))), quantity=int(bool(CLASSIFIER.match(word))),
                animate=int(animate(word)), place=int(bool(PLACE.search(word))),
                temporal=int(bool(TIME.fullmatch(word))))


def ngrams(text, width):
    for left in range(len(text)):
        for right in range(left + 1, min(len(text), left + width) + 1):
            yield left, right


@dataclass
class SparseHead:
    vectorizer: DictVectorizer
    model: LogisticRegression

    @classmethod
    def fit(cls, samples):
        features, labels = zip(*samples)
        vectorizer = DictVectorizer()
        model = LogisticRegression(max_iter=400, random_state=93)
        model.fit(vectorizer.fit_transform(features), labels)
        return cls(vectorizer, model)

    def winners(self, features):
        for values in self.model.predict_proba(self.vectorizer.transform(features)):
            index = values.argmax()
            yield str(self.model.classes_[index]), float(values[index])


@dataclass
class Sources:
    weights: dict
    width: int
    spans: SparseHead
    stats: dict

    @classmethod
    def fit(cls, rows):
        sentences, examples = [], []
        width = 0
        for row in rows:
            mentions = defaultdict(set)
            for event in row["gold"]["events"]:
                for origin, start, end in event["roles"].values():
                    mentions[origin].add((start, end))
            for origin, turn in enumerate(row["turns"]):
                text = turn["text"]
                positions = {offset: index for index, offset in enumerate(utf16_offsets(text))}
                bounds = {(positions[start], positions[end]) for start, end in mentions[origin]}
                width = max([width] + [right - left for left, right in bounds])
                labels = bio_labels(text, bounds)
                if labels is not None:
                    sentences.append((text, labels))
                examples.append((text, bounds))
        samples = [(span_features(text, left, right), "span" if (left, right) in bounds else "none")
                   for text, bounds in examples for left, right in ngrams(text, width)]
        info = dict(width=width, turns=len(examples), excluded_chains=len(examples) - len(sentences),
                    positives=sum(len(bounds) for _, bounds in examples), enumerated=len(samples))
        return cls(fit_sequence(sentences), width, SparseHead.fit(samples), info)

    def propose(self, turns, arm):
        if arm not in ("D", "E", "union", "local"):
            raise ValueError("unknown source model")
        found = set()
        for origin, turn in enumerate(turns):
            text = turn["text"]
            offsets = utf16_offsets(text)
            if arm != "E":
                found.update((origin, offsets[left], offsets[right])
                             for left, right in sequence_mentions(text, self.weights))
            if arm != "D":
                spans = list(ngrams(text, self.width))
                scores = self.spans.winners([span_features(text, *bounds) for bounds in spans])
                found.update((origin, offsets[left], offsets[right])
                             for (left, right), (label, _) in zip(spans, scores, strict=True) if label == "span")
        return sorted(found)


def pairs(turns, candidates, context, mentions, *, local=False, blocked=None):
    """Only observed predicates, not gold spans or decoder-selected events, may receive arguments."""
    revised, deadlines = link._deadlines(turns, context, False)
    segments = context["segments"]
    texts = [turn["text"] for turn in turns]
    positions = [{offset: index for index, offset in enumerate(utf16_offsets(text))} for text in texts]
    sources = defaultdict(list)
    for span in mentions:
        origin, begin, finish = span
        features = span_features(texts[origin], positions[origin][begin], positions[origin][finish])
        sources[origin].append((span, features))
    participants = set()
    dyadic = []
    for turn in turns:
        participants.add(turn["speaker"])
        dyadic.append(len(participants) == 2)
    for candidate in candidates:
        predicate = tuple(candidate["span"])
        target, start, end = predicate
        if predicate in revised:
            if blocked is not None:
                blocked.update({(predicate, span): "revision" for span in mentions})
            continue
        left, right = positions[target][start], positions[target][end]
        text = texts[target]
        verb = text[left:right]
        kind = predicate_kind(verb)
        first = max(0, target - link._WINDOW)
        for origin in range(first, target + 1):
            historical = origin < target
            same = turns[target]["speaker"] == turns[origin]["speaker"]
            for span, features in sources[origin]:
                word = features["word"]
                if historical:
                    reason = None
                    if local:
                        reason = "local_ablation"
                    elif segments[origin] != segments[target]:
                        reason = "segment"
                    elif target >= deadlines.get(origin, len(turns)):
                        reason = "unavailable_origin"
                    elif word in THIRD or word in {"你们", "自己"}:
                        reason = "pronoun"
                    elif word == "你":
                        if not dyadic[target] or origin + 1 != target or same:
                            reason = "addressee"
                    elif not same and re.search(r"[我你]|本人|自己", word):
                        reason = "speaker"
                    if reason:
                        if blocked is not None:
                            blocked[predicate, span] = reason
                        continue
                    side, gap = "history", ""
                elif span[2] <= start:
                    side, gap = "before", text[positions[target][span[2]]:left]
                elif span[1] >= end:
                    side, gap = "after", text[right:positions[target][span[1]]]
                else:
                    if blocked is not None:
                        blocked[predicate, span] = "overlap"
                    continue
                yield (predicate, span), dict(features, side=side, verb=verb, kind=kind,
                    offset=str(target - origin), direction=side + "/" + kind,
                    person=side + str(features["animate"]), distance=side + str(len(gap)),
                    marker=side + "/" + features["before"], same=int(same),
                    target_left=text[max(0, left - 1):left], target_right=text[right:right + 1],
                    clause=int(bool(PUNCT.search(gap))), gap=gap,
                    active=int("fusion:alternative" not in candidate["evidence"]),
                    predicate_score=candidate["score"])
