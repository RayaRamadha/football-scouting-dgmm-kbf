import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.similarity import center, cosine


def test_cosine_basic():
    t = np.array([1.0, 0.0])
    M = np.array([[2.0, 0.0], [0.0, 3.0], [-1.0, 0.0]])
    assert np.allclose(cosine(t, M), [1.0, 0.0, -1.0])


def test_cosine_zero_norm_is_zero():
    assert cosine(np.array([1.0, 1.0]), np.zeros((1, 2)))[0] == 0.0


def test_centering_removes_saturation():
    rng = np.random.default_rng(0)
    X = rng.uniform(0.4, 0.9, (200, 6))                 # semua positif -> kosinus jenuh
    raw = cosine(X[0], X[1:])
    cen = cosine(*(lambda c: (c[0], c[1:]))(center(X, X.mean(0))))
    assert raw.std() < cen.std()
