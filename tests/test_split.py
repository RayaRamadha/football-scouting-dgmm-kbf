import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.split import split_group


def _g(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"primary_position": rng.choice(["ST", "LW", "RW"], n, p=[.6, .25, .15])})


def test_default_is_80_20():
    assert config.TEST_SIZE == 0.2
    tr, te = split_group(_g())
    assert (len(tr), len(te)) == (400, 100)


def test_disjoint_and_complete():
    tr, te = split_group(_g(), 0.2, seed=1)
    assert set(tr).isdisjoint(te) and set(tr) | set(te) == set(range(500))


def test_stratified_by_position():
    g = _g()
    tr, te = split_group(g, 0.2, seed=1)
    full = g["primary_position"].value_counts(normalize=True)
    part = g.iloc[te]["primary_position"].value_counts(normalize=True)
    assert (full - part).abs().max() < 0.02


def test_reproducible_and_seed_dependent():
    g = _g()
    a, b = split_group(g, 0.2, seed=3), split_group(g, 0.2, seed=3)
    assert np.array_equal(a[1], b[1])
    assert not np.array_equal(a[1], split_group(g, 0.2, seed=4)[1])


def test_no_stratification_when_a_class_is_singleton():
    g = pd.DataFrame({"primary_position": ["ST"] * 50 + ["LW"]})
    tr, te = split_group(g, 0.2, seed=0)
    assert len(tr) + len(te) == 51
