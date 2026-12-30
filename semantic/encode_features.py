"""LLMLingua-venv offline encoder pass for exported V75 data.

Usage (from HEART-R7-S84-Local with offline env vars set):
  & python -B semantic/encode_features.py \
      --data tmp/semantic-data --out tmp/semantic-encode
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
S84 = HERE.parent
TMP_ROOT = (S84 / "tmp").resolve()
sys.path.insert(0, str(HERE))

import encoder  # noqa: E402


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _under_tmp(path: Path, label: str) -> Path:
    resolved = path.resolve()
    if TMP_ROOT not in resolved.parents:
        raise ValueError(f"{label} must stay below S84/tmp")
    return resolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=encoder.MODEL_DIR)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    data = _under_tmp(args.data, "--data")
    out = _under_tmp(args.out, "--out")
    if out.exists():
        raise ValueError("--out must be fresh")
    encoder.configure_offline()

    import numpy as np
    import torch
    import transformers

    with np.load(data / "texts.npz", allow_pickle=False) as pack:
        keys = [str(x) for x in pack["keys"].tolist()]
        texts = [str(x) for x in pack["texts"].tolist()]
    if len(keys) != len(texts) or not keys:
        raise ValueError("bad exported text table")
    for key, text in zip(keys, texts, strict=True):
        if not isinstance(text, str) or not text or encoder.text_key(text) != key:
            raise ValueError("exported text key mismatch")

    model_dir = args.model.resolve()
    pin_names = ("config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json")
    model_pins = {}
    for name in pin_names:
        path = model_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        model_pins[name] = _sha_file(path)

    started = time.perf_counter()
    load_started = time.perf_counter()
    model, tokenizer = encoder.load_local_encoder(model_dir)
    load_seconds = time.perf_counter() - load_started
    projection = encoder.projection_matrix()
    features, meta = encoder.encode_texts(
        texts, model, tokenizer, projection, batch_size=args.batch_size
    )
    total_seconds = time.perf_counter() - started

    # Causal batch-1 probe on distinct development window texts (no data read
    # outside the exported allowed windows).
    latency = None
    if (data / "dev.npz").is_file():
        lookup = dict(zip(keys, texts, strict=True))
        with np.load(data / "dev.npz", allow_pickle=False) as devpack:
            dev_keys = []
            for group in ("talkDev", "qaDev"):
                if group in devpack.files:
                    for value in devpack[group].tolist():
                        value = str(value)
                        if value not in dev_keys:
                            dev_keys.append(value)
        samples = []
        for key in dev_keys:
            _feat, probe = encoder.encode_texts(
                [lookup[key]], model, tokenizer, projection, batch_size=1
            )
            samples.append(probe["inference_seconds"] * 1000.0)
        if samples:
            latency = {
                "texts": len(samples),
                "batch_size": 1,
                "ms_mean": float(np.mean(samples)),
                "ms_p50_p95": np.percentile(samples, [50, 95]).tolist(),
            }

    out.mkdir(parents=True)
    proj_path = out / "projection.npy"
    with proj_path.open("xb") as handle:
        np.save(handle, projection, allow_pickle=False)
    payload = {f"f_{key}": feat for key, feat in zip(keys, features, strict=True)}
    payload["keys"] = np.array(keys, dtype=str)
    feat_path = out / "features.npz"
    with feat_path.open("xb") as handle:
        np.savez(handle, **payload)

    summary = {
        "model_dir": str(model_dir),
        "model_pins_sha256": model_pins,
        "representation": "AutoModel.last_hidden_state",
        "classifier_probabilities_used": False,
        "offset_unit": "python_codepoint",
        "alignment": "mean_over_covering_tokens; special/empty offsets ignored",
        "missing_characters": "zero",
        "whitespace_characters": "masked to zero after per-character std scaling",
        "projection": {
            "seed": encoder.PROJECTION_SEED,
            "shape": list(projection.shape),
            "dtype": str(projection.dtype),
            "file": proj_path.name,
            "sha256": _sha_file(proj_path),
        },
        "features": {
            "file": feat_path.name,
            "unique_texts": len(keys),
            "characters": sum(map(len, texts)),
            "max_characters": max(map(len, texts)),
            "sha256": _sha_file(feat_path),
        },
        "timing": {
            "model_load_seconds": load_seconds,
            "encode_seconds": meta["inference_seconds"],
            "wall_seconds": total_seconds,
            "mean_encode_ms_per_text_batched": (
                1000.0 * meta["inference_seconds"] / len(keys)
            ),
            "dev_single_text_encoder_latency": latency,
        },
        "tokenization": {
            "batch_size": meta["batch_size"],
            "batches": meta["batches"],
            "max_tokens": meta["max_tokens"],
            "is_fast": True,
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
        },
        "offline_env": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": "S84/tmp/hf-home",
            "HUGGINGFACE_HUB_CACHE": "S84/tmp/hf-hub-cache",
            "HF_HUB_CACHE": "S84/tmp/hf-hub-cache",
            "TORCH_HOME": "S84/tmp/torch-home",
            "XDG_CACHE_HOME": "S84/tmp/xdg-cache",
            "TEMP": "S84/tmp/temp",
        },
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
        },
    }
    (out / "encode.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({
        "features": summary["features"],
        "timing": summary["timing"],
        "projection_sha256": summary["projection"]["sha256"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
