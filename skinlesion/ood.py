"""Out-of-distribution (OOD) scoring: "is this image something the model was built for?"

The classifier always answers with one of its seven lesion classes, even for a photo of a cat. These scores
measure how far an image is from the training images. Higher score = more out-of-distribution.
All functions take numpy arrays and are independent of any web code.
"""
from __future__ import annotations

import numpy as np


def fit_mahalanobis(feats: np.ndarray, labels: np.ndarray, n_classes: int = 7, ridge: float = 1e-3) -> dict:
    """Class-conditional Gaussians with one shared covariance, fitted on penultimate-layer features."""
    feats = feats.astype(np.float64)
    means = np.stack([feats[labels == c].mean(0) for c in range(n_classes)])
    centred = feats - means[labels]
    cov = centred.T @ centred / len(feats)
    cov += ridge * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    return {"means": means.astype(np.float32), "precision": np.linalg.inv(cov).astype(np.float32)}


def mahalanobis_score(feats: np.ndarray, stats: dict) -> np.ndarray:
    """Squared Mahalanobis distance to the nearest class mean."""
    d = feats[:, None, :].astype(np.float32) - stats["means"][None]
    return ((d @ stats["precision"]) * d).sum(-1).min(1)


def knn_score(feats: np.ndarray, bank: np.ndarray, k: int = 10) -> np.ndarray:
    """1 - mean cosine similarity to the k nearest training features."""
    def unit(a: np.ndarray) -> np.ndarray:
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)

    sims = unit(feats.astype(np.float32)) @ unit(bank.astype(np.float32)).T
    return 1.0 - np.sort(sims, axis=1)[:, -k:].mean(1)


def energy_score(logits: np.ndarray) -> np.ndarray:
    """Negative log-sum-exp of the logits (low energy = confident / in-distribution)."""
    m = logits.max(1, keepdims=True)
    return -(m[:, 0] + np.log(np.exp(logits - m).sum(1)))


def msp_score(probs: np.ndarray) -> np.ndarray:
    """1 - maximum softmax probability."""
    return 1.0 - probs.max(1)


class ScopeGate:
    """Out-of-scope decision for an ensemble: one kNN feature bank per member; each member's distance is
    standardised with validation statistics, the standardised scores are averaged, and the image is out of scope
    when the average exceeds ``threshold``. Fitted by scripts/fit_ood.py."""

    def __init__(self, banks, mus, sds, threshold, members, k: int = 10):
        self.banks = [np.asarray(b, dtype=np.float32) for b in banks]
        self.mus, self.sds = [float(m) for m in mus], [float(s) for s in sds]
        self.threshold, self.members, self.k = float(threshold), list(members), k

    def score(self, feats_per_member) -> np.ndarray:
        parts = [(knn_score(np.atleast_2d(f), b, self.k) - m) / s
                 for f, b, m, s in zip(feats_per_member, self.banks, self.mus, self.sds)]
        return np.mean(parts, axis=0)

    def decide(self, feats_per_member) -> dict:
        s = float(self.score(feats_per_member)[0])
        return {"score": round(s, 4), "threshold": round(self.threshold, 4), "out_of_scope": s > self.threshold}

    def save(self, path) -> None:
        # Stored as unit vectors: the kNN score only uses directions (cosine), and normalising first means
        # half precision cannot underflow small-magnitude features to zero.
        arrays = {f"bank_{i}": (b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)).astype(np.float16)
                  for i, b in enumerate(self.banks)}
        np.savez_compressed(path, mus=np.array(self.mus), sds=np.array(self.sds), threshold=np.array(self.threshold),
                            members=np.array(self.members), k=np.array(self.k), **arrays)

    @classmethod
    def load(cls, path) -> "ScopeGate":
        z = np.load(path, allow_pickle=False)
        n = len(z["mus"])
        return cls([z[f"bank_{i}"] for i in range(n)], z["mus"], z["sds"], float(z["threshold"]),
                   [str(m) for m in z["members"]], int(z["k"]))
