"""HEART R7 S87 event87 offline predictor.

  parser-venv python -B -X utf8 event87/predict.py \
      --input input.jsonl --output new-output.jsonl [--sidecar new-sidecar.jsonl]

Standard output is identical in schema to lab85/predict85.py. Wide candidate
coverage (K=256) feeds the trained event87 joint frame scorer; no future turns
are read for earlier turns. Optional sidecar carries polarity/quotation/
reporting/modality judgments without changing standard triples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
TMP_ROOT = ROOT / "tmp" / "event87"
sys.path[:0] = [str(HERE), str(ROOT / "model86"), str(ROOT / "lab85"),
                str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import features as F  # noqa: E402
import net  # noqa: E402
import judgment as J  # noqa: E402
from proposal import propose_wide, BUDGET, BOUNDARY_K, SPAN_K  # noqa: E402
from neural import tag75  # noqa: E402


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle(weights_dir: Path | None = None):
    default = HERE / "serving" if (HERE / "serving" / "weights.npz").is_file() else HERE
    folder = (weights_dir or default).resolve()
    config_path = folder / "config.json"
    weights_path = folder / "weights.npz"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"config.json and weights.npz required in {folder}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if sha_file(weights_path) != config.get("weights_sha256"):
        raise ValueError("event87 weights hash mismatch")
    params, mean, std, data = net.load_model(weights_path)
    proj = {k: data[k].astype(np.float32) for k in ("proj_span", "proj_text", "proj_std")}
    if mean.shape != (F.FEATURE_DIM,) or std.shape != (F.FEATURE_DIM,):
        raise ValueError("event87 normalizer geometry mismatch")
    return config, params, mean, std, proj


def overlaps(a, b) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def predict_dialogue(turns, store, tagger, config, params, mean, std, proj):
    import predict85 as P
    threshold = float(config["threshold"])
    max_frames = int(config["max_frames"])
    budget = int(config.get("candidate_budget", BUDGET))
    bk = int(config.get("boundary_k", BOUNDARY_K))
    sk = int(config.get("span_k", SPAN_K))
    triples = []
    for turn_index, turn in enumerate(turns):
        text = turn["text"]
        candidates = []
        for base, piece in P.chunks(text):
            feat = store.get(piece)
            prob = tag75.predict(tagger, feat)
            options = [tuple(tuple(int(x) for x in s) for s in opt)
                       for opt in propose_wide(piece, prob, budget, bk, sk)]
            X, kept = F.extract_features(piece, prob, feat, options, proj)
            if not kept:
                continue
            scores = net.predict_proba(X, params, mean, std)
            for j, option in enumerate(kept):
                shifted = tuple((int(l) + int(base), int(r) + int(base)) for l, r in option)
                candidates.append({
                    "option": shifted, "score": float(scores[j]),
                    "p_conf": float(X[j, 0]), "a_conf": float(X[j, 5]),
                    "t_conf": float(X[j, 10]),
                })
        candidates.sort(key=lambda c: (-c["score"], c["option"]))
        picked, predicates = [], []
        for cand in candidates:
            if cand["score"] < threshold:
                break
            pred = cand["option"][0]
            if any(overlaps(pred, old) for old in predicates):
                continue
            picked.append(cand)
            predicates.append(pred)
            if len(picked) >= max_frames:
                break
        for cand in picked:
            pred_span = cand["option"][0]
            score = cand["score"]
            for role, role_idx, role_conf in (("actor", 1, cand["a_conf"]),
                                               ("theme", 2, cand["t_conf"])):
                span = cand["option"][role_idx]
                conf = max(0.0, min(1.0, 0.7 * score + 0.3 * role_conf))
                triples.append({
                    "predicate": [turn_index, int(pred_span[0]), int(pred_span[1])],
                    "role": role,
                    "span": [turn_index, int(span[0]), int(span[1])],
                    "confidence": round(float(conf), 6),
                })
    triples.sort(key=lambda t: (
        t["predicate"][0], t["predicate"][1], t["predicate"][2],
        0 if t["role"] == "actor" else 1,
        t["span"][0], t["span"][1], t["span"][2]))
    return {"triples": triples}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, default=None)
    args = parser.parse_args()
    source = args.input.resolve()
    target = args.output.resolve()
    sidecar = args.sidecar.resolve() if args.sidecar else None
    if sidecar == target:
        raise ValueError("sidecar and prediction outputs must be distinct")
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {target}")
    if sidecar is not None and sidecar.exists():
        raise FileExistsError(f"refusing to overwrite existing sidecar: {sidecar}")
    (TMP_ROOT / "temp").mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP_ROOT / "temp")
    os.environ["QQ_BRIDGE_TEST_LIVE"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[k] = "1"
    import predict85 as P
    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(P.validate_input_row(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"invalid input line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("input is empty")
    config, params, mean, std, proj = load_bundle()
    tagger = P.load_frozen_model()
    store = P.FeatureStore()
    needed = []
    for turns in rows:
        for turn in turns:
            for _base, piece in P.chunks(turn["text"]):
                if P.text_key(piece) not in store.features:
                    needed.append(piece)
    if needed:
        store.ensure(sorted(set(needed)))
    outputs = [predict_dialogue(turns, store, tagger, config, params, mean, std, proj) for turns in rows]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in outputs:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    if sidecar is not None:
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with sidecar.open("x", encoding="utf-8", newline="\n") as handle:
            for turns, row in zip(rows, outputs, strict=True):
                handle.write(json.dumps(J.analyze_dialogue(turns, row["triples"]),
                                        ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
