"""Small numpy MLP scorer with deterministic training and frozen inference."""
from __future__ import annotations

import numpy as np


def init_params(dim: int, hidden: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "W1": (rng.standard_normal((dim, hidden)) * np.sqrt(2.0 / dim)).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "W2": (rng.standard_normal((hidden, 1)) * np.sqrt(1.0 / hidden)).astype(np.float32),
        "b2": np.zeros(1, dtype=np.float32),
    }


def forward(X: np.ndarray, params: dict[str, np.ndarray], cache: bool = False):
    z1 = X @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0.0)
    logits = h @ params["W2"] + params["b2"]
    if not cache:
        return logits[:, 0]
    return logits[:, 0], (X, z1, h)


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def predict_proba(X: np.ndarray, params: dict[str, np.ndarray],
                  mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return np.zeros(0, dtype=np.float32)
    Xs = ((X - mean) / std).astype(np.float32)
    return sigmoid(forward(Xs, params)).astype(np.float32)


def train_mlp(X: np.ndarray, y: np.ndarray, *, hidden: int = 24,
              epochs: int = 36, batch: int = 256, lr: float = 3e-3,
              weight_decay: float = 1e-4, pos_weight: float = 5.0,
              seed: int = 8601, noise_std: float = 0.0,
              noise_idx: np.ndarray | None = None):
    """Fit a one-hidden-layer ReLU MLP; returns (params, mean, std)."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    mean = X.mean(axis=0).astype(np.float32)
    std = (X.std(axis=0) + 1e-5).astype(np.float32)
    Xs = np.ascontiguousarray((X - mean) / std, dtype=np.float32)
    params = init_params(X.shape[1], hidden, seed)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(val) for k, val in params.items()}
    rng = np.random.default_rng(seed)
    n = len(Xs)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for _epoch in range(epochs):
        order = rng.permutation(n)
        for begin in range(0, n, batch):
            idx = order[begin:begin + batch]
            xb, yb = Xs[idx].copy(), y[idx]
            if noise_std > 0.0 and noise_idx is not None and len(noise_idx):
                # Mitigate the train-fold confidence inflation of the frozen
                # tagger: perturb probability-derived features during fitting
                # and drop them for a fraction of rows so structural/encoder
                # cues remain useful on unseen inputs.
                noise = rng.normal(0.0, noise_std, (len(xb), len(noise_idx))).astype(np.float32)
                gate = (rng.random((len(xb), len(noise_idx))) < 0.5).astype(np.float32)
                xb[:, noise_idx] += noise * gate
                drop = (rng.random(len(xb)) < 0.15).astype(np.float32)[:, None]
                xb[:, noise_idx] *= (1.0 - drop)
            logits, (_, z1, h) = forward(xb, params, cache=True)
            p = sigmoid(logits)
            # weighted BCE gradient w.r.t. logits
            pos_factor = 1.0 + (pos_weight - 1.0) * yb
            dlogits = (p * pos_factor - pos_weight * yb) / max(1, len(idx))
            dlogits = dlogits.astype(np.float32)[:, None]
            grads = {}
            grads["W2"] = h.T @ dlogits + weight_decay * params["W2"]
            grads["b2"] = dlogits.sum(axis=0)
            dh = dlogits @ params["W2"].T
            dz1 = dh * (z1 > 0.0)
            grads["W1"] = xb.T @ dz1 + weight_decay * params["W1"]
            grads["b1"] = dz1.sum(axis=0)
            step += 1
            for k in params:
                m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
                v[k] = beta2 * v[k] + (1 - beta2) * (grads[k] ** 2)
                mhat = m[k] / (1 - beta1 ** step)
                vhat = v[k] / (1 - beta2 ** step)
                params[k] = (params[k] - lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)
    return params, mean, std


def save_model(path, params, mean, std, extra: dict[str, np.ndarray] | None = None) -> None:
    payload = dict(params)
    payload["norm_mean"] = np.asarray(mean, dtype=np.float32)
    payload["norm_std"] = np.asarray(std, dtype=np.float32)
    if extra:
        payload.update({k: np.asarray(v) for k, v in extra.items()})
    with open(path, "wb") as handle:
        np.savez(handle, **payload)


def load_model(path):
    with np.load(path, allow_pickle=False) as z:
        data = {k: np.array(z[k], copy=True) for k in z.files}
    required = {"W1", "b1", "W2", "b2", "norm_mean", "norm_std"}
    if not required.issubset(data):
        raise ValueError("model archive missing required tensors")
    params = {k: data[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}
    return params, data["norm_mean"].astype(np.float32), data["norm_std"].astype(np.float32), data
