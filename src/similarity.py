"""Cosine Similarity untuk peringkat kandidat (Subbab 3.9)."""
from __future__ import annotations

import numpy as np


def cosine(target: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Kosinus antara vektor `target` (p,) dan tiap baris `M` (n, p). Nol bila norma nol."""
    target = np.asarray(target, dtype=float)
    M = np.asarray(M, dtype=float)
    den = np.linalg.norm(M, axis=1) * np.linalg.norm(target)
    num = M @ target
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def center(X: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Pusatkan vektor dengan rata-rata populasi pembanding (Persamaan 2.8 / 3.7)."""
    return np.asarray(X, dtype=float) - mu
