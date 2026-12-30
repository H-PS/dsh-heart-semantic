"""Fit on train only and emit portable coefficients on stdout."""
import json

from .corpus import load
from .rank import features
from .spans import Dialogue, Frame


def fit():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    examples = []
    labels = []
    for row in load("train"):
        events = row["gold"]["events"]
        dialogue = Dialogue(row["turns"], events)
        for event in events:
            gold = {(item["role"], tuple(item["span"])) for item in event["arguments"]}
            frame = Frame(dialogue, tuple(event["predicate"]))
            for proposal in frame.generate(4):
                examples.append(features(frame, proposal))
                labels.append(int((proposal.role, proposal.span) in gold))
    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(examples)
    model = LogisticRegression(C=1.0, solver="liblinear", random_state=90, max_iter=500).fit(matrix, labels)
    result = {"bias": float(model.intercept_[0])}
    result.update(zip(vectorizer.get_feature_names_out(), model.coef_[0], strict=True))
    return {name: round(float(weight), 8) for name, weight in result.items()}


if __name__ == "__main__":
    print(json.dumps(fit(), ensure_ascii=False, sort_keys=True, indent=2))
