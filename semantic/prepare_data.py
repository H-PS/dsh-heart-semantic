"""Parser-venv exporter for the allowed V75 training/development data.

Reads only v69/authored, v69/openFit, v73/learning/extra.txt and the two
V70 development sets. Writes text and numeric labels to a fresh directory
below HEART-R7-S84-Local/tmp; stdout contains counts/hashes only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S84 = HERE.parent
TMP_ROOT = (S84 / "tmp").resolve()
V66 = HERE.parents[1] / "HEART-R7-V66-Local"
sys.path[:0] = [str(V66 / "v75"), str(V66 / "v73"), str(V66)]


def _configure_temp():
    for name in ("temp", "torch-home"):
        (TMP_ROOT / name).mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = str(TMP_ROOT / "temp")
    os.environ["TEMP"] = str(TMP_ROOT / "temp")
    os.environ["TMPDIR"] = str(TMP_ROOT / "temp")
    os.environ["TORCH_HOME"] = str(TMP_ROOT / "torch-home")


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _labels(text, i, gold):
    import numpy as np
    from core73 import native

    y = np.zeros((len(text), 9), dtype=np.float32)
    index = {u: j for j, u in enumerate(native.offsets(text))}
    for p, r, s in gold:
        if p[0] != i:
            continue
        for span, offset in [(p, 0), (s, 3 if r == "actor" else 6)]:
            if span[0] != i:
                continue
            a, b = index[span[1]], index[span[2]]
            y[a, offset] = 1.0
            y[b - 1, offset + 1] = 1.0
            y[a:b, offset + 2] = 1.0
    return y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if TMP_ROOT not in out.parents or out.exists():
        raise ValueError("--out must be a fresh directory below S84/tmp")
    _configure_temp()

    import numpy as np
    from core73 import (BASE73, ROOT, annotated, digest, extract, pins73,
                        rows, windows)
    from eval70 import verify_group

    if pins73() != json.loads((BASE73 / "freeze.json").read_bytes()):
        raise ValueError("V73 parent pins changed")

    # Same training inputs and pins as v75/experiment.py::train().
    parent = json.loads((BASE73 / "model.json").read_bytes())
    examples = []
    for name in ["authored", "openFit"]:
        folder = ROOT / "v69" / name
        for fname in ["input.jsonl", "gold.jsonl"]:
            if digest(folder / fname) != parent["edges"]["inputs"][name + "/" + fname]:
                raise ValueError("training data drift: " + name + "/" + fname)
        examples.extend(
            (d["turns"], extract(g["triples"]))
            for d, g in zip(rows(folder / "input.jsonl"),
                            rows(folder / "gold.jsonl"), strict=True)
        )
    extra = BASE73 / "learning/extra.txt"
    if digest(extra) != parent["trainpins"]["extra"]:
        raise ValueError("extra training data drift")
    examples.extend(annotated(line)
                    for line in extra.read_text(encoding="utf-8").splitlines())

    train_texts, train_labels = [], []
    for turns, gold in examples:
        for i, turn in enumerate(turns):
            text = turn["text"]
            train_texts.append(text)
            train_labels.append(_labels(text, i, gold))
    if not train_texts:
        raise ValueError("empty training set")

    all_texts, all_keys, seen = [], [], set()

    def record_text(text):
        key = _text_key(text)
        if key not in seen:
            seen.add(key)
            all_keys.append(key)
            all_texts.append(text)
        return key

    train_keys = [record_text(t) for t in train_texts]
    max_len = max(len(t) for t in train_texts)
    labels_arr = np.zeros((len(train_texts), max_len, 9), dtype=np.float32)
    masks_arr = np.zeros((len(train_texts), max_len), dtype=np.bool_)
    lengths = np.zeros(len(train_texts), dtype=np.int32)
    for i, (text, y) in enumerate(zip(train_texts, train_labels, strict=True)):
        n = len(text)
        labels_arr[i, :n] = y
        masks_arr[i, :n] = np.array([not c.isspace() for c in text], dtype=bool)
        lengths[i] = n

    dev_meta, dev_keys = {}, {}
    for group in ("talkDev", "qaDev"):
        folder = ROOT / "v70" / group
        verify_group(folder)
        data = rows(folder / "input.jsonl")
        keys = []
        for dialog in data:
            for item, _mapping in windows(dialog["turns"]):
                text = item["turns"][-1]["text"]
                keys.append(record_text(text))
        if not keys:
            raise ValueError("empty dev set: " + group)
        dev_keys[group] = keys
        dev_meta[group] = {
            "dialogues": len(data),
            "windows": len(keys),
            "distinct_window_texts": len(set(keys)),
        }

    out.mkdir(parents=True)
    np.savez_compressed(
        out / "texts.npz",
        keys=np.array(all_keys, dtype=str),
        texts=np.array(all_texts, dtype=str),
    )
    np.savez_compressed(
        out / "train.npz",
        keys=np.array(train_keys, dtype=str),
        lengths=lengths,
        labels=labels_arr,
        masks=masks_arr,
    )
    np.savez_compressed(
        out / "dev.npz",
        **{group: np.array(keys, dtype=str)
           for group, keys in dev_keys.items()},
    )
    summary = {
        "train": {
            "dialogues": len(examples),
            "turns": len(train_texts),
            "characters": sum(map(len, train_texts)),
            "max_length": max_len,
            "label_shape": list(labels_arr.shape),
        },
        "dev": dev_meta,
        "unique_texts": len(all_texts),
        "unique_characters": sum(map(len, all_texts)),
        "source": "V66 allowed train + V70 talkDev/qaDev only",
        "parent_pins_verified": True,
        "files": {},
    }
    for name in ("texts.npz", "train.npz", "dev.npz"):
        summary["files"][name] = _sha_file(out / name)
    (out / "export.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
