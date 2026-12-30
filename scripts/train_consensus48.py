"""Regenerate only the auxiliary voter from the three SELECT46 training partitions."""
import argparse
from hashlib import sha256
import json

from scripts.research_segments11 import examples, train
from scripts.selector44 import sources
from s90_lanes.predicate.consensus import AUXILIARY, AUXILIARY_SHA


TRAIN = {
    'seed': '8f89ec0af6a1e94330ac28f5ba5b164edf1506870dcc92473da3d103627fd409',
    'argument': '9ccf7b3425a730d5f7e35c93f5bc50d932c466cf8bdc3733ff47ec5394c0d7f7',
    'external': 'ec65fe3fd0b66354bb80026acb7cf4576565eec233c4b963223ff85a79c1b5ff',
}


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()


def fit():
    inputs = sources()
    rows = []
    for name, digest in TRAIN.items():
        if sha256(encode(inputs[name])).hexdigest() != digest:
            raise ValueError('training input mismatch: ' + name)
        rows.extend(inputs[name])
    payload = encode(train(list(examples(rows))))
    if sha256(payload).hexdigest() != AUXILIARY_SHA:
        raise ValueError('refit differs from SELECT46')
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    payload = fit()
    if args.write:
        AUXILIARY.write_bytes(payload)
    if AUXILIARY.read_bytes() != payload:
        raise SystemExit('installed segment artifact does not match refit')
    print(AUXILIARY.name, len(payload), AUXILIARY_SHA)
