"""Rebuild the fixed-point BIO artifact from the train partition only."""
from hashlib import sha256
import json

from s90_lanes.eval.dataset import read_rows
from scripts import research25 as study


def train():
    rows = read_rows('train')
    samples = [(row, list(study.features(row['turns'], study.api.predict_candidates(row['turns']))))
               for row in rows]
    encoder, tags, local, intercept, transitions = study.fit(samples, 'typed')
    if intercept.any():
        raise ValueError('unexpected intercept')
    scale = 100000
    weights = {name: (vector * scale).round().astype(int).tolist()
               for name, vector in zip(encoder.feature_names_, local, strict=True)}
    return dict(tags=tags, scale=scale, weights=weights,
                transitions=(transitions * scale).round().astype(int).tolist(),
                train_sha256=sha256((study.ROOT / 's90_lanes/eval/data/train/rows.jsonl').read_bytes()).hexdigest())


if __name__ == '__main__':
    print(json.dumps(train(), ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False))
