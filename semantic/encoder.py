"""Offline local BERT character encoder for the S84 semantic control.

Only ``last_hidden_state`` is used; token-classification logits/compression
probabilities are never read. Token offsets are aligned to Python code points,
which is the character geometry expected by V75's ``pool75.propose``.
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np

IN_DIM = 768
OUT_DIM = 256
PROJECTION_SEED = 8401
MODEL_DIR = Path(r"E:\work\llmlingua-model")
S84_ROOT = Path(__file__).resolve().parents[1]
S84_TMP = S84_ROOT / "tmp"


def configure_offline(runtime_root: Path | None = None) -> Path:
    """Force local-only caches and temporary paths below S84/tmp."""
    tmp = Path(runtime_root) if runtime_root is not None else S84_TMP
    tmp = tmp.resolve()
    if tmp != S84_TMP.resolve() and S84_TMP.resolve() not in tmp.parents:
        raise ValueError("runtime paths must stay below S84/tmp")
    for name in ("hf-home", "hf-hub-cache", "transformers-cache",
                 "torch-home", "temp", "xdg-cache"):
        (tmp / name).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HOME"] = str(tmp / "hf-home")
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(tmp / "hf-hub-cache")
    os.environ["HF_HUB_CACHE"] = str(tmp / "hf-hub-cache")
    os.environ["TRANSFORMERS_CACHE"] = str(tmp / "transformers-cache")
    os.environ["TORCH_HOME"] = str(tmp / "torch-home")
    os.environ["XDG_CACHE_HOME"] = str(tmp / "xdg-cache")
    os.environ["TMP"] = str(tmp / "temp")
    os.environ["TEMP"] = str(tmp / "temp")
    os.environ["TMPDIR"] = str(tmp / "temp")
    return tmp


def projection_matrix(in_dim: int = IN_DIM, out_dim: int = OUT_DIM,
                      seed: int = PROJECTION_SEED) -> np.ndarray:
    """Fixed, data-independent 768->256 Gaussian projection."""
    rng = np.random.default_rng(int(seed))
    matrix = rng.standard_normal((int(in_dim), int(out_dim))).astype(np.float32)
    return (matrix / np.float32(np.sqrt(in_dim))).astype(np.float32)


def align_offsets(offsets, hidden, n_chars: int) -> np.ndarray:
    """Mean-pool token vectors by fast-tokenizer offset; zero uncovered chars.

    Offsets are Python code-point [start, end) pairs. Empty/special-token
    offsets (start >= end) and out-of-range parts are ignored.
    """
    n_chars = int(n_chars)
    if n_chars < 1:
        raise ValueError("n_chars must be positive")
    off = np.asarray(offsets)
    hid = np.asarray(hidden, dtype=np.float32)
    if off.ndim != 2 or off.shape[1] != 2:
        raise ValueError("offsets must have shape (tokens, 2)")
    if hid.ndim != 2 or hid.shape[0] != off.shape[0]:
        raise ValueError("hidden and offsets token counts must match")
    acc = np.zeros((n_chars, hid.shape[1]), dtype=np.float32)
    count = np.zeros(n_chars, dtype=np.float32)
    for token, (left, right) in enumerate(off.tolist()):
        left, right = max(0, int(left)), min(n_chars, int(right))
        if left >= right:
            continue
        acc[left:right] += hid[token]
        count[left:right] += 1.0
    covered = count > 0
    acc[covered] /= count[covered, None]
    return acc


def character_features(text: str, offsets, hidden, projection: np.ndarray) -> np.ndarray:
    """Return unmasked (len(text), 256) char features with V75-style scaling."""
    if not isinstance(text, str) or not text:
        raise ValueError("text must be a non-empty string")
    raw = align_offsets(offsets, hidden, len(text))
    proj = np.asarray(projection, dtype=np.float32)
    if proj.ndim != 2 or proj.shape[0] != raw.shape[1] or proj.shape[1] != OUT_DIM:
        raise ValueError("projection shape mismatch")
    z = (raw @ proj).astype(np.float32)
    z /= np.maximum(z.std(axis=1, keepdims=True), np.float32(1e-5))
    mask = np.array([not ch.isspace() for ch in text], dtype=bool)
    z[~mask] = 0.0
    if not np.isfinite(z).all():
        raise ValueError("non-finite encoder features")
    return z.astype(np.float32, copy=False)


def load_local_encoder(model_dir: Path | None = None):
    """Load local fast tokenizer + base encoder with network disabled."""
    configure_offline()
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    path = Path(model_dir) if model_dir is not None else MODEL_DIR
    if not (path / "model.safetensors").is_file():
        raise FileNotFoundError(f"missing local safetensors: {path}")
    tokenizer = AutoTokenizer.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False, use_fast=True
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("a fast tokenizer with offset mapping is required")
    model = AutoModel.from_pretrained(
        str(path), local_files_only=True, trust_remote_code=False,
        use_safetensors=True
    )
    if int(model.config.hidden_size) != IN_DIM:
        raise ValueError("unexpected encoder hidden size")
    model.to("cpu")
    model.eval()
    return model, tokenizer


def encode_texts(texts, model, tokenizer, projection: np.ndarray | None = None,
                 batch_size: int = 16):
    """Encode texts into per-code-point (len(text), 256) feature arrays."""
    import torch

    texts = list(texts)
    if not texts or any(not isinstance(t, str) or not t for t in texts):
        raise ValueError("texts must be non-empty strings")
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if projection is None:
        projection = projection_matrix()
    projection = np.asarray(projection, dtype=np.float32)
    if projection.shape != (IN_DIM, OUT_DIM):
        raise ValueError("projection must have shape (768, 256)")

    features = []
    max_tokens = 0
    batches = 0
    started = time.perf_counter()
    for begin in range(0, len(texts), batch_size):
        batch = texts[begin:begin + batch_size]
        encoded = tokenizer(
            batch, padding=True, truncation=False,
            return_offsets_mapping=True, add_special_tokens=True
        )
        offsets = encoded["offset_mapping"]
        input_ids = torch.tensor(encoded["input_ids"], dtype=torch.long)
        attention = torch.tensor(encoded["attention_mask"], dtype=torch.long)
        width = int(input_ids.shape[1])
        limit = int(min(getattr(tokenizer, "model_max_length", 512) or 512, 512))
        if width > limit:
            raise ValueError("input exceeds model position limit; no truncation allowed")
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention,
            "return_dict": True,
        }
        if "token_type_ids" in encoded:
            kwargs["token_type_ids"] = torch.tensor(
                encoded["token_type_ids"], dtype=torch.long
            )
        with torch.inference_mode():
            output = model(**kwargs)
        hidden = output.last_hidden_state.detach().cpu().numpy()
        if hidden.shape[0] != len(batch) or hidden.shape[2] != IN_DIM:
            raise ValueError("unexpected encoder output shape")
        max_tokens = max(max_tokens, width)
        batches += 1
        for row, text in enumerate(batch):
            features.append(
                character_features(text, offsets[row][:width], hidden[row], projection)
            )
    meta = {
        "texts": len(texts),
        "characters": sum(len(t) for t in texts),
        "batch_size": batch_size,
        "batches": batches,
        "max_tokens": max_tokens,
        "inference_seconds": time.perf_counter() - started,
    }
    return features, meta


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
