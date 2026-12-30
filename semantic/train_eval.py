"""Train the V75 tagger on BERT character features and evaluate talkDev/qaDev.

Runs under the parser-venv; all data stay local and no blind/private corpus is
read. Uses the same tag75.py, pool75.py, training export and V75 evaluation
geometry as the V75 baseline, replacing only the 256-d character features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
S84 = HERE.parent
TMP_ROOT = (S84 / "tmp").resolve()
V66 = HERE.parents[1] / "HEART-R7-V66-Local"
sys.path[:0] = [
    str(HERE),
    str(V66 / "v75"),
    str(V66 / "v73"),
    str(V66),
]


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


def greedy(text, scores, options, native):
    idx = {v: i for i, v in enumerate(native.offsets(text))}
    for key in options[:1]:
        confidence = []
        for r, (left, right) in enumerate(key):
            a, b = idx[left], idx[right]
            confidence.append(float((
                scores[a, 3 * r] + scores[b - 1, 3 * r + 1]
                + scores[a:b, 3 * r + 2].mean()
            ) / 3))
        if min(confidence) >= 0.5:
            return [key]
    return []


def evaluate(rt, model, group, link, features, text_key):
    import numpy as np
    from core73 import extract, globalkey, native, render, rows, windows
    from decode73 import forward
    from eval70 import verify_group
    from spans.pool75 import propose
    from neural import tag75

    folder = V66 / "v70" / group
    verify_group(folder)
    data = rows(folder / "input.jsonl")
    results = []
    elapsed = []
    windows_seen = 0
    for dialog in data:
        rt.task.rt.cache.clear()
        history = dict(general=[], v69=[])
        group_out = {k: set() for k in ["old", "top", "8", "24", "top_keep", "union"]}
        for item, mapping in windows(dialog["turns"]):
            _, _, _context, _, _base, rich = forward(
                rt, item, mapping, history, link
            )
            text = item["turns"][-1]["text"]
            key = text_key(text)
            if key not in features:
                raise ValueError("missing encoder features for dev window")
            feat = features[key]
            if feat.shape != (len(text), 256):
                raise ValueError("correctly shaped features expected")
            j = len(mapping) - 1
            start = time.perf_counter()
            prob = tag75.predict(model, feat)
            opts = propose(text, prob, 24)
            kept = greedy(text, prob, opts, native)
            elapsed.append(1000.0 * (time.perf_counter() - start))
            windows_seen += 1

            def convert(option):
                return globalkey(tuple((j, *span) for span in option), mapping)

            group_out["old"].update(globalkey(k, mapping) for k in rich)
            for mode, items in [
                ("top", opts[:1]),
                ("8", opts[:8]),
                ("24", opts),
                ("top_keep", kept),
            ]:
                group_out[mode].update(map(convert, items))
        group_out["union"] = group_out["old"] | group_out["24"]
        results.append(group_out)

    def stats(gold, keys):
        exact = {x for k in keys for x in extract(render(k, 1))}
        preds = {p for p, _r, _s in gold}
        counts = [
            max([len(extract(render(k, 1)) & gold)
                 for k in keys if k[0] == p] or [0])
            for p in preds
        ]
        c = Counter(
            events=len(preds),
            pool=len(keys),
            accessible=len(preds & {k[0] for k in keys}),
            both=counts.count(2),
            one=counts.count(1),
            slots=len(gold & exact),
            tp=len(gold & exact),
            fp=len(exact - gold),
            fn=len(gold - exact),
        )
        return c

    out = {}
    gold = rows(folder / "gold.jsonl")
    for mode in results[0]:
        c = Counter()
        for g, b in zip(gold, results, strict=True):
            c.update(stats(extract(g["triples"]), b[mode]))
        denom = c["events"] + c["both"] + c["one"]
        c["upper"] = ((2 * c["both"] + c["one"]) / denom) if denom else 0.0
        if mode in ("top", "top_keep"):
            c["precision"] = c["tp"] / max(1, c["tp"] + c["fp"])
            c["recall"] = c["tp"] / max(1, c["tp"] + c["fn"])
            c["micro_f1"] = 2 * c["tp"] / max(
                1, 2 * c["tp"] + c["fp"] + c["fn"]
            )
            c["development_f1"] = c["micro_f1"]
        else:
            for field in ("tp", "fp", "fn"):
                del c[field]
        out[mode] = dict(c)
    out["increment_ms_p50_p95"] = (
        np.percentile(elapsed, [50, 95]).tolist() if elapsed else [0.0, 0.0]
    )
    out["windows"] = windows_seen
    out["dialogues"] = len(data)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _configure_temp()
    data_dir = args.data.resolve()
    feat_dir = args.features.resolve()
    out_dir = args.out.resolve()
    for label, path in (("--data", data_dir), ("--features", feat_dir)):
        if TMP_ROOT not in path.parents:
            raise ValueError(f"{label} must stay below S84/tmp")
    if out_dir != S84.resolve() and S84.resolve() not in out_dir.parents:
        raise ValueError("--out must stay inside HEART-R7-S84-Local")
    for name in ("weights.npz", "projection.npy", "report.json"):
        if (out_dir / name).exists():
            raise ValueError("refusing to overwrite existing " + name)

    import numpy as np
    from core73 import (BASE, BASE73, ROOT, SafeRuntime, native, pins73)
    from encoder import projection_matrix, text_key
    from neural import tag75

    if pins73() != json.loads((BASE73 / "freeze.json").read_bytes()):
        raise ValueError("V73 parent pins changed")

    export = json.loads((data_dir / "export.json").read_bytes())
    for name, digest_value in export["files"].items():
        if _sha_file(data_dir / name) != digest_value:
            raise ValueError("export file drift: " + name)
    encode = json.loads((feat_dir / "encode.json").read_bytes())
    projection = np.load(feat_dir / "projection.npy", allow_pickle=False)
    if not np.array_equal(projection, projection_matrix()):
        raise ValueError("projection file mismatch")
    if _sha_file(feat_dir / "projection.npy") != encode["projection"]["sha256"]:
        raise ValueError("projection hash mismatch")
    if _sha_file(feat_dir / "features.npz") != encode["features"]["sha256"]:
        raise ValueError("features hash mismatch")

    with np.load(feat_dir / "features.npz", allow_pickle=False) as pack:
        feature_keys = [str(x) for x in pack["keys"].tolist()]
        features = {
            key: np.array(pack[f"f_{key}"], dtype=np.float32, copy=True)
            for key in feature_keys
        }
    for key, feat in features.items():
        if feat.ndim != 2 or feat.shape[1] != 256 or not np.isfinite(feat).all():
            raise ValueError("invalid encoded feature: " + key)

    with np.load(data_dir / "train.npz", allow_pickle=False) as pack:
        train_keys = [str(x) for x in pack["keys"].tolist()]
        lengths = np.array(pack["lengths"], dtype=np.int64, copy=True)
        labels = np.array(pack["labels"], dtype=np.float32, copy=True)
        masks = np.array(pack["masks"], dtype=bool, copy=True)
    if len(train_keys) != len(lengths) or labels.shape[0] != len(train_keys):
        raise ValueError("train export shape mismatch")
    samples = []
    for i, (key, length) in enumerate(zip(train_keys, lengths, strict=True)):
        if key not in features:
            raise ValueError("missing train feature")
        x = features[key]
        if x.shape != (int(length), 256):
            raise ValueError("train feature shape mismatch")
        y = labels[i, :int(length)].copy()
        mask = masks[i, :int(length)].astype(np.float32)[:, None]
        samples.append((x * mask, y))
    train_count = {
        "dialogues": int(export["train"]["dialogues"]),
        "turns": len(train_keys),
        "characters": int(sum(int(x) for x in lengths)),
        "max_length": int(max(int(x) for x in lengths)),
    }
    ref_path = ROOT / "v75/run/report.json"
    ref = json.loads(ref_path.read_bytes()) if ref_path.is_file() else None
    if ref is not None:
        expected = ref["train"]
        if any(train_count[k] != expected[k] for k in train_count):
            raise ValueError("training counts differ from V75 baseline")

    fit_started = time.perf_counter()
    model = tag75.fit(samples)
    fit_seconds = time.perf_counter() - fit_started

    link = json.loads((BASE / "model.json").read_bytes())
    link["edges"] = json.loads((BASE73 / "model.json").read_bytes())["edges"]
    runtime = SafeRuntime()
    scores = {
        group: evaluate(runtime, model, group, link, features, text_key)
        for group in ("talkDev", "qaDev")
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_path = out_dir / "weights.npz"
    tag75.save(model, weights_path)
    reloaded = tag75.load(weights_path)
    if not all(np.array_equal(reloaded[k], model[k]) for k in model):
        raise ValueError("weights roundtrip mismatch")
    with (out_dir / "projection.npy").open("xb") as handle:
        np.save(handle, projection, allow_pickle=False)

    report = {
        "version": "HEART-R7-S84-semantic-offline-control",
        "scope": "development only (talkDev, qaDev); no blind/private data",
        "train": dict(train_count, fit_seconds=fit_seconds),
        "metrics": scores,
        "encoder": {
            "model_dir": encode["model_dir"],
            "model_pins_sha256": encode["model_pins_sha256"],
            "representation": encode["representation"],
            "classifier_probabilities_used": encode["classifier_probabilities_used"],
            "offset_unit": encode["offset_unit"],
            "alignment": encode["alignment"],
            "projection": encode["projection"],
            "timing": encode["timing"],
            "features": encode["features"],
            "tokenization": encode["tokenization"],
            "offline_env": encode["offline_env"],
            "versions": encode["versions"],
        },
        "metric_notes": {
            "top": "first proposed frame per window; precision/micro_f1 computed over role triples",
            "top_keep": "top frame kept only when all three role confidences >= 0.5",
            "8/24": "candidate-pool recall diagnostics, not end-to-end predictions",
            "increment_ms_p50_p95": "tag75.predict + pool75.propose(24) + greedy per window with cached features",
        },
        "artifacts": {
            "weights.npz": _sha_file(weights_path),
            "projection.npy": _sha_file(out_dir / "projection.npy"),
            "features.npz": encode["features"]["sha256"],
            "weights_roundtrip_exact": True,
            "source_data_export": export,
        },
        "baseline_v75": ref,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "train": report["train"],
        "metrics": scores,
        "weights_sha256": report["artifacts"]["weights.npz"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
