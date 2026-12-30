"""LLMLingua-venv child: encode only the texts requested by predict85.py.

Reads a JSON list of strings, writes an NPZ keyed by SHA-256 text hash. The
local encoder is loaded with local_files_only=True and offline caches below
HEART-R7-S85-Local/tmp/semantic. No network or external service is used.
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
sys.path.insert(0, str(ROOT / "semantic"))
import encoder  # noqa: E402


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    out = args.out.resolve()
    tmp_root = (ROOT / "tmp" / "semantic").resolve()
    if tmp_root not in out.parents:
        raise ValueError("--out must stay below HEART-R7-S85-Local/tmp/semantic")
    if out.exists():
        raise ValueError("--out must be fresh")

    texts = json.loads(args.texts_json.read_text(encoding="utf-8"))
    if (not isinstance(texts, list) or not texts or
            any(not isinstance(t, str) or not t for t in texts)):
        raise ValueError("texts must be a non-empty list of strings")
    if len(set(texts)) != len(texts):
        raise ValueError("texts must be unique")

    encoder.configure_offline(tmp_root / "hf")
    model_dir = Path(os.environ.get(
        "HEART_LLMLINGUA_MODEL", str(ROOT.parent / "llmlingua-model")
    )).resolve()
    model, tokenizer = encoder.load_local_encoder(model_dir)
    features, meta = encoder.encode_texts(
        texts, model, tokenizer, encoder.projection_matrix(),
        batch_size=args.batch_size,
    )
    payload = {f"f_{text_key(text)}": feat
               for text, feat in zip(texts, features, strict=True)}
    payload["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    with out.open("xb") as handle:
        np.savez(handle, **payload)


if __name__ == "__main__":
    main()
