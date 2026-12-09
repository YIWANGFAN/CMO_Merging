"""Small dependency-free Gaussian-process surrogate used by CMP.

The implementation deliberately uses only NumPy.  The merging search has at
most five decision variables and normally fewer than one hundred exact labels,
so a compact exact GP is both fast and easier to deploy than an additional ML
runtime dependency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class SurrogateConfig:
    """Runtime policy for exact and surrogate evaluations."""

    enabled: bool = True
    initial_exact: int = 25
    exact_per_generation: int = 5
    max_exact: int = -1
    final_verify: int = 0
    min_train: int = 8
    uncertainty_beta: float = 1.0
    noise: float = 1e-5
    length_scale: float = 0.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RBFGaussianProcess:
    """Independent multi-output GPs sharing an RBF covariance matrix."""

    def __init__(
        self,
        noise: float = 1e-5,
        length_scale: float = 0.0,
        min_train: int = 8,
    ) -> None:
        self.noise = float(max(noise, 1e-10))
        self.requested_length_scale = float(length_scale)
        self.min_train = int(max(2, min_train))
        self.x = np.empty((0, 0), dtype=np.float64)
        self.y = np.empty((0, 0), dtype=np.float64)
        self.y_mean = np.empty(0, dtype=np.float64)
        self.y_scale = np.empty(0, dtype=np.float64)
        self.length_scale = 1.0
        self._chol: np.ndarray | None = None
        self._alpha: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self._chol is not None and len(self.x) >= self.min_train

    @staticmethod
    def _pairwise_sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=1, keepdims=True)
        b2 = np.sum(b * b, axis=1, keepdims=True).T
        return np.maximum(a2 + b2 - 2.0 * a @ b.T, 0.0)

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        denom = max(self.length_scale * self.length_scale, 1e-12)
        return np.exp(-0.5 * self._pairwise_sqdist(a, b) / denom)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RBFGaussianProcess":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
            raise ValueError("x and y must be 2-D arrays with the same row count")
        self.x, self.y = x.copy(), y.copy()
        self._chol = None
        self._alpha = None
        if len(x) < self.min_train:
            return self

        self.y_mean = np.mean(y, axis=0)
        self.y_scale = np.std(y, axis=0)
        self.y_scale = np.where(self.y_scale < 1e-6, 1.0, self.y_scale)
        y_standard = (y - self.y_mean) / self.y_scale

        if self.requested_length_scale > 0:
            self.length_scale = self.requested_length_scale
        else:
            distances = np.sqrt(self._pairwise_sqdist(x, x))
            nonzero = distances[distances > 1e-9]
            self.length_scale = float(np.median(nonzero)) if nonzero.size else 1.0
            self.length_scale = max(self.length_scale, 0.05)

        kernel = self._kernel(x, x)
        jitter = self.noise
        eye = np.eye(len(x), dtype=np.float64)
        for _ in range(8):
            try:
                self._chol = np.linalg.cholesky(kernel + jitter * eye)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if self._chol is None:
            return self
        self._alpha = np.linalg.solve(
            self._chol.T, np.linalg.solve(self._chol, y_standard)
        )
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if not self.ready or self._alpha is None or self._chol is None:
            raise RuntimeError("surrogate is not fitted")
        cross = self._kernel(x, self.x)
        mean_standard = cross @ self._alpha
        solved = np.linalg.solve(self._chol, cross.T)
        variance = np.maximum(1.0 - np.sum(solved * solved, axis=0), 1e-9)
        mean = mean_standard * self.y_scale + self.y_mean
        std = np.sqrt(variance)[:, None] * self.y_scale[None, :]
        return mean, std

    def min_distance(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        if len(self.x) == 0:
            return np.ones(len(x), dtype=np.float64)
        return np.sqrt(np.min(self._pairwise_sqdist(x, self.x), axis=1))


def farthest_point_indices(
    x: np.ndarray,
    count: int,
    preferred: int = 0,
    seed: int = 42,
) -> list[int]:
    """Choose a deterministic, space-filling subset and keep preferred rows."""

    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    count = min(max(int(count), 0), len(x))
    if count == 0:
        return []
    chosen = list(range(min(max(preferred, 0), count, len(x))))
    if not chosen:
        chosen = [int(np.random.default_rng(seed).integers(len(x)))]
    while len(chosen) < count:
        remaining = [i for i in range(len(x)) if i not in chosen]
        distances = RBFGaussianProcess._pairwise_sqdist(x[remaining], x[chosen])
        next_index = remaining[int(np.argmax(np.min(distances, axis=1)))]
        chosen.append(next_index)
    return chosen
