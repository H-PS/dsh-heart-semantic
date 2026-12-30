"""Portable discriminative scores; fitting requires the offline training stack only."""
from functools import lru_cache
import json
import math
from pathlib import Path


@lru_cache(maxsize=3)
def coefficients(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf-8"))


def probability(weights, features):
    margin = weights["bias"] + sum(weights.get(key, 0.) * value for key, value in features.items())
    return 1 / (1 + math.exp(-max(-40., min(40., margin))))


def fit(features, labels, positive_cost):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = DictVectorizer(sparse=False)
    matrix = vectorizer.fit_transform(features)
    estimator = LogisticRegression(C=.35, class_weight={0: 1., 1: positive_cost}, random_state=90,
                                   solver="liblinear", max_iter=500).fit(matrix, labels)
    weights = dict(zip(vectorizer.get_feature_names_out(), estimator.coef_[0], strict=True))
    weights["bias"] = estimator.intercept_[0]
    return {key: round(float(value), 8) for key, value in weights.items()}
