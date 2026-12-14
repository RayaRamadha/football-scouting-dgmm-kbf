"""Pembagian latih/uji per kelompok posisi (dilakukan di tahap pemodelan)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def split_group(g: pd.DataFrame, test_size: float = config.TEST_SIZE, seed: int = config.SPLIT_SEED):
    """Bagi pemain satu kelompok posisi menjadi latih/uji, stratifikasi menurut posisi utama.

    Return (idx_train, idx_test): indeks posisi (0..N-1) pada `g`, terurut naik.
    """
    from sklearn.model_selection import train_test_split
    pos = g["primary_position"].to_numpy()
    counts = pd.Series(pos).value_counts()
    strat = pos if counts.min() >= 2 else None
    idx = np.arange(len(g))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    return np.sort(tr), np.sort(te)
