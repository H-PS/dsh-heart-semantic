"""Strict86 offline CLI: same schema as model86/lab85, strict86 weights."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = ROOT.parent
V66 = WORK / "HEART-R7-V66-Local"
TMP_ROOT = ROOT / "tmp" / "strict86"
sys.path[:0] = [str(HERE), str(ROOT / "model86"), str(ROOT / "lab85"),
                str(V66 / "v75"), str(V66 / "v73"), str(V66)]

import features as F  # noqa: E402
import net  # noqa: E402

_spec = importlib.util.spec_from_file_location("model86_predict", ROOT / "model86" / "predict.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bundle():
    config_path = HERE / "config.json"
    weights_path = HERE / "weights.npz"
    if not config_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError("strict86/config.json and weights.npz are required")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if sha_file(weights_path) != config.get("weights_sha256"):
        raise ValueError("strict86 weights hash mismatch")
    params, mean, std, data = net.load_model(weights_path)
    proj = {k: data[k].astype(np.float32) for k in ("proj_span", "proj_text", "proj_std")}
    if mean.shape != (F.FEATURE_DIM,) or std.shape != (F.FEATURE_DIM,):
        raise ValueError("strict86 normalizer geometry mismatch")
    return config, params, mean, std, proj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.input.resolve()
    target = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {target}")
    (TMP_ROOT / "temp").mkdir(parents=True, exist_ok=True)
    os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = str(TMP_ROOT / "temp")
    os.environ["QQ_BRIDGE_TEST_LIVE"] = "0"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[k] = "1"
    rows = []
    for line_no, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(M.validate_input_row(json.loads(line)))
        except Exception as exc:
            raise ValueError(f"invalid input line {line_no}: {exc}") from exc
    if not rows:
        raise ValueError("input is empty")
    import predict85 as P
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
    output_rows = [M.predict_dialogue(turns, store, tagger, config, params, mean, std, proj)
                   for turns in rows]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8", newline="\n") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
