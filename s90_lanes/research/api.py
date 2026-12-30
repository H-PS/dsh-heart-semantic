from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

from s90_integrated.schema import validate_turns

from .core import (
    PRONOUNS, ROLES, TIME_WORDS, lexical_counts, load_records, materialize_gold,
    resolve_annotation, u16_offsets,
)
from .decoding import decode_events
from .spans import COMPLEMENTS, morphological_spans, open_spans, proposals, token_context


def _cp_bounds(turns: list[dict[str, str]], span: list[int]) -> tuple[int, int]:
    offsets = u16_offsets(turns[span[0]]["text"])
    reverse = {value: index for index, value in enumerate(offsets)}
    return reverse[span[1]], reverse[span[2]]


def _context(text: str, start: int, end: int, radius: int = 4) -> str:
    left = text[max(0, start - radius):start]
    right = text[end:min(len(text), end + radius)]
    return f"{left}[{text[start:end]}]{right}"


def _role_features(value: str, predicate: str, context: str, side: str) -> str:
    return f"{side}|{side}|{value}|{predicate}|{context}"


def _short_mentions(words, predicates):
    return {word for word in words if len(word) <= 4 and not any(
        predicate in word for predicate in predicates if len(predicate) > 1)}


@dataclass
class DModel:
    use_history: bool = True
    predicate_vectorizer: TfidfVectorizer | None = None
    predicate_clf: LogisticRegression | None = None
    role_vectorizer: TfidfVectorizer | None = None
    role_clf: LogisticRegression | None = None
    predicate_lexicon: set[str] = field(default_factory=set)
    mention_lexicon: set[str] = field(default_factory=set)
    role_priors: dict[str, str] = field(default_factory=dict)
    fitted_records: int = 0

    def fit(self, records: list[dict[str, Any]]) -> "DModel":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from threadpoolctl import threadpool_limits

        predicate_texts: list[str] = []
        predicate_labels: list[str] = []
        role_texts: list[str] = []
        role_labels: list[str] = []
        role_counter: Counter[tuple[str, str]] = Counter()
        self.predicate_lexicon = set()
        self.mention_lexicon = set()
        self.role_priors.clear()
        for record in records:
            turns = record["turns"]
            predicates = [event["predicate"] for event in materialize_gold(record)]
            intervals = {span[0]: [] for span in predicates}
            for span in predicates:
                intervals.setdefault(span[0], []).append(_cp_bounds(turns, span))
            for turn_index, turn in enumerate(turns):
                text = turn["text"]
                for index in range(len(text)):
                    label = "O"
                    for start, end in intervals.get(turn_index, []):
                        if index == start:
                            label = "B"
                            break
                        if start < index < end:
                            label = "I"
                            break
                    predicate_texts.append(token_context(text, index))
                    predicate_labels.append(label)
            for event in record.get("events", []):
                predicate = str(event["predicate"].get("text", ""))
                if predicate:
                    self.predicate_lexicon.add(predicate)
                predicate_span = resolve_annotation(turns, event["predicate"])
                if predicate_span is None:
                    continue
                pstart, pend = _cp_bounds(turns, predicate_span)
                ptext = turns[predicate_span[0]]["text"]
                for argument in event.get("arguments", []):
                    value = str(argument.get("text", ""))
                    if value:
                        self.mention_lexicon.add(value)
                    role = str(argument.get("role", ""))
                    if not value or role not in ROLES:
                        continue
                    role_counter[(value, role)] += 1
                    argument_span = resolve_annotation(turns, argument)
                    side = "prior" if argument_span[0] < predicate_span[0] else "left" if argument_span[1] < predicate_span[1] else "right"
                    role_texts.append(_role_features(value, predicate, _context(ptext, pstart, pend, 7), side))
                    role_labels.append(role)
        self.mention_lexicon = _short_mentions(self.mention_lexicon, self.predicate_lexicon)
        self.fitted_records = len(records)
        self.predicate_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=1, sublinear_tf=True)
        matrix = self.predicate_vectorizer.fit_transform(predicate_texts)
        self.predicate_clf = LogisticRegression(max_iter=700, class_weight="balanced", random_state=0)
        with threadpool_limits(limits=1, user_api="blas"):
            self.predicate_clf.fit(matrix, predicate_labels)
        self.role_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=1, sublinear_tf=True)
        role_matrix = self.role_vectorizer.fit_transform(role_texts)
        self.role_clf = LogisticRegression(max_iter=700, class_weight="balanced", random_state=0)
        with threadpool_limits(limits=1, user_api="blas"):
            self.role_clf.fit(role_matrix, role_labels)
        for value in self.mention_lexicon:
            options = [(count, role) for (surface, role), count in role_counter.items() if surface == value]
            if options:
                self.role_priors[value] = max(options)[1]
        return self

    def _token_probabilities(self, text: str) -> list[dict[str, float]]:
        if not text:
            return []
        contexts = [token_context(text, index) for index in range(len(text))]
        matrix = self.predicate_vectorizer.transform(contexts)
        values = self.predicate_clf.predict_proba(matrix)
        classes = list(self.predicate_clf.classes_)
        return [{label: float(row[pos]) for pos, label in enumerate(classes)} for row in values]

    def predicate_candidates(self, turns: list[dict[str, str]]) -> list[dict[str, Any]]:
        candidates = []
        for turn_index, turn in enumerate(turns):
            text = turn["text"]
            probabilities = self._token_probabilities(text)
            morphology = {(start, end): score for start, end, score in morphological_spans(text)}
            scores = {key: (min(0.54, score), ["d:morph-backoff"]) for key, score in morphology.items()}
            for start, end in open_spans(text):
                begin = probabilities[start].get("B", 0.0)
                inside = [probabilities[index].get("I", 0.0) for index in range(start + 1, end)]
                boundary = 1 - probabilities[end].get("I", 0.0) if end < len(text) else 1.0
                score = (begin * 2 + sum(inside) + boundary * 0.5) / (2.5 + len(inside))
                if (start, end) in morphology:
                    score = 0.55 * score + 0.45 * morphology[start, end]
                if score >= 0.32 and begin >= 0.12:
                    scores[start, end] = score, ["d:char-ngram", "d:bio"]
            for word in sorted(self.predicate_lexicon):
                start = text.find(word)
                while start >= 0:
                    end = start + len(word)
                    score = 0.59 + 0.39 * probabilities[start].get("B", 0.0)
                    if len(word) > 1 or score > 0.67:
                        scores[start, end] = score, ["d:train-lexicon", "d:char-ngram"]
                    start = text.find(word, start + 1)
            candidates.extend(proposals(turn_index, text, scores, self.mention_lexicon))
        return candidates

    def score_roles(self, predicate, context, mentions):
        if not mentions:
            return []
        samples = [_role_features(item["text"], predicate, context, item["side"]) for item in mentions]
        probabilities = self.role_clf.predict_proba(self.role_vectorizer.transform(samples))
        results = []
        for item, row in zip(mentions, probabilities, strict=True):
            scores = dict(zip(self.role_clf.classes_, row, strict=True))
            hint = item["hint_role"]
            prior = self.role_priors.get(item["text"])
            best = str(self.role_clf.classes_[int(row.argmax())])
            role = best if scores[best] > 0.52 and not item["explicit"] and best == prior else hint
            value = 0.68 * item["strength"] + 0.24 * scores.get(role, 0.0) + 0.08 * (role == prior)
            results.append((role, float(value)))
        return results

    def decode(self, turns: list[dict[str, str]]) -> dict[str, Any]:
        return decode_events(self, turns, "D", "character_1_4gram_BIO_and_interval_selection", 0.57)


@dataclass
class EModel:
    use_history: bool = True
    predicate_counts: Counter[str] = field(default_factory=Counter)
    role_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    predicate_lexicon: set[str] = field(default_factory=set)
    mention_lexicon: set[str] = field(default_factory=set)
    fitted_records: int = 0
    use_pos: bool = False
    tokenizer: str = "longest-match"

    def fit(self, records: list[dict[str, Any]]) -> "EModel":
        for record in records:
            materialize_gold(record)
        self.predicate_counts, self.role_counts = lexical_counts(records)
        self.predicate_lexicon = set(self.predicate_counts)
        self.mention_lexicon = _short_mentions((word for word, _role in self.role_counts), self.predicate_lexicon)
        self.fitted_records = len(records)
        if self.use_pos:
            import jieba
            self.tokenizer = f"jieba-posseg-{jieba.__version__}"
        return self

    def _segments(self, text: str):
        cursor = 0
        if self.use_pos:
            from jieba import posseg
            for word, tag in posseg.cut(text):
                if not text.startswith(word, cursor):
                    raise ValueError("POS tokenizer changed the input text")
                yield cursor, cursor + len(word), word, tag
                cursor += len(word)
            return
        lexicon = sorted(self.predicate_lexicon | self.mention_lexicon | TIME_WORDS, key=len, reverse=True)
        while cursor < len(text):
            word = next((value for value in lexicon if text.startswith(value, cursor)), text[cursor])
            yield cursor, cursor + len(word), word, ""
            cursor += len(word)

    def predicate_candidates(self, turns: list[dict[str, str]]) -> list[dict[str, Any]]:
        candidates = []
        for turn_index, turn in enumerate(turns):
            text = turn["text"]
            scores = {(start, end): (score, ["e:morphology"]) for start, end, score in morphological_spans(text)}
            for start, end, word, tag in self._segments(text):
                frequency = self.predicate_counts[word]
                if word in PRONOUNS or word in TIME_WORDS or word in {"会", "要", "没有", "可能", "请"}:
                    continue
                if frequency or tag.startswith(("v", "a")):
                    prior = (frequency + 1) / (frequency + 2)
                    score = 0.54 + 0.42 * prior + 0.05 * bool(tag)
                    if word in COMPLEMENTS and start > 0:
                        score -= 0.16
                    if tag and end < len(text) and text[end] in COMPLEMENTS and len(word) <= 2:
                        scores[start, end + 1] = 0.87, ["e:pos-complement"]
                    scores[start, end] = score, ["e:" + self.tokenizer, "e:frequency-prior"]
            candidates.extend(proposals(turn_index, text, scores, self.mention_lexicon))
        return candidates

    def score_roles(self, predicate, context, mentions):
        results = []
        for item in mentions:
            value, role = item["text"], item["hint_role"]
            total = sum(self.role_counts[value, label] for label in ROLES)
            probability = (self.role_counts[value, role] + 1) / (total + len(ROLES))
            results.append((role, 0.76 * item["strength"] + 0.24 * probability))
        return results

    def decode(self, turns: list[dict[str, str]]) -> dict[str, Any]:
        return decode_events(self, turns, "E", "token_morphology_probability_and_role_constraints", 0.58)


def fit_d(records: list[dict[str, Any]] | None = None) -> DModel:
    return DModel().fit(load_records() if records is None else records)


def fit_e(records: list[dict[str, Any]] | None = None) -> EModel:
    return EModel().fit(load_records() if records is None else records)


_default_d = lru_cache(maxsize=1)(fit_d)
_default_e = lru_cache(maxsize=1)(fit_e)


def decode_d(turns: list[dict[str, str]]) -> dict[str, Any]:
    return _default_d().decode(validate_turns(turns))


def decode_e(turns: list[dict[str, str]]) -> dict[str, Any]:
    return _default_e().decode(validate_turns(turns))
