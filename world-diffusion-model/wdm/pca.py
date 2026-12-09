"""The fixed projection Pi: PCA from 768 to k dims with ONE global scale.

    Pi(z) = U^T (z - mu) / scale,   U = top-k eigenvectors of the token covariance

One global scale (not per-component whitening): U is orthogonal, so squared
distances in the kept subspace equal those in the full space, and the expected
squared reconstruction error is exactly the sum of the dropped eigenvalues.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


class PCAAccumulator:
    """Streams token batches; keeps only the first and second moments (float64)."""

    def __init__(self, dim: int = 768):
        self.n = 0
        self.s1 = np.zeros(dim)
        self.s2 = np.zeros((dim, dim))

    def add(self, z: np.ndarray) -> None:
        """Adds a batch of tokens of any shape whose last axis is dim."""
        z = np.asarray(z, dtype=np.float64).reshape(-1, self.s1.shape[0])
        self.n += len(z)
        self.s1 += z.sum(0)
        self.s2 += z.T @ z

    def spectrum(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(mean, eigenvalues descending, eigenvectors as columns)."""
        if self.n < 2:
            raise ValueError("need at least 2 tokens")
        mu = self.s1 / self.n
        cov = self.s2 / self.n - np.outer(mu, mu)
        w, V = np.linalg.eigh((cov + cov.T) / 2)
        return mu, np.clip(w[::-1], 0, None), V[:, ::-1]

    def fit(self, k: int = 384) -> "PCA":
        """Projection onto the top k eigenvectors, scaled so the kept dims have unit variance on average."""
        mu, w, V = self.spectrum()
        scale = np.sqrt(w[:k].sum() / k)
        return PCA(mu.astype(np.float32), V[:, :k].astype(np.float32), np.float32(scale), w)


@dataclass
class PCA:
    mu: np.ndarray        # (768,)
    U: np.ndarray         # (768, k)
    scale: np.float32
    eigvals: np.ndarray   # full spectrum, descending

    @property
    def k(self) -> int:
        return self.U.shape[1]

    def kept(self, k: int | None = None) -> float:
        """Share of token variance kept by the top k components."""
        k = self.k if k is None else k
        return float(self.eigvals[:k].sum() / self.eigvals.sum())

    def project(self, z: np.ndarray) -> np.ndarray:
        """Tokens (..., 768) to (..., k) float32: centred, projected, divided by the global scale."""
        return ((np.asarray(z, np.float32) - self.mu) @ self.U / self.scale).astype(np.float32)

    def unproject(self, p: np.ndarray) -> np.ndarray:
        """Back to 768 dims (the dropped directions come back as zero)."""
        return (np.asarray(p, np.float32) * self.scale) @ self.U.T + self.mu

    def save(self, path: str | Path) -> None:
        np.savez(path, mu=self.mu, U=self.U, scale=self.scale, eigvals=self.eigvals)

    @classmethod
    def load(cls, path: str | Path) -> "PCA":
        d = np.load(path)
        return cls(d["mu"], d["U"], np.float32(d["scale"]), d["eigvals"])
