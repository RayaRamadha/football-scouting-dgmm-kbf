"""Knowledge-Based Filtering: kendala manajerial dan relaksasi otomatis (Subbab 3.8).

Filter klaster dan posisi tidak pernah dilonggarkan. Urutan relaksasi (Gambar 3.19):
  1. Kendala keras: posisi, batas usia, batas nilai pasar.
  2. Bila kosong: nilai pasar +10% per ronde (majemuk), maksimal 5 ronde (hingga +61%).
  3. Bila masih kosong: usia +1 tahun per ronde, maksimal 5 ronde, dengan batas nilai
     hasil relaksasi terakhir.
  4. Bila masih kosong: gagal.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config


def position_mask(positions: pd.Series, position: str) -> pd.Series:
    """True bila `position` ada di daftar posisi pemain (pemain multi-posisi tetap dihitung).

    Pencocokan per kode (bukan substring), agar 'CB' tidak cocok dengan 'LCB' dan sejenisnya.
    """
    pat = rf"(?:^|,\s*){re.escape(position)}(?:\s*,|$)"
    return positions.astype("string").str.contains(pat, regex=True).fillna(False).astype(bool)


@dataclass
class KBFResult:
    candidates: pd.DataFrame
    max_value_used: float
    max_age_used: float
    relax_log: list = field(default_factory=list)
    status: str = "ok"                 # ok | relaxed | failed
    n_pool: int = 0                    # ukuran pool klaster (tanpa target)
    n_position: int = 0                # sisa setelah filter posisi
    message: str = ""


def run_kbf(pool: pd.DataFrame, position: str, max_age: float, max_value: float,
            value_pct: float = config.VALUE_RELAX_PCT,
            value_rounds: int = config.VALUE_RELAX_ROUNDS,
            age_years: int = config.AGE_RELAX_YEARS,
            age_rounds: int = config.AGE_RELAX_ROUNDS) -> KBFResult:
    """Terapkan kendala pada `pool` (kandidat dalam klaster yang sama, target sudah dikeluarkan).

    `pool` wajib memuat kolom player_positions, age, dan value_eur.
    """
    pos_ok = position_mask(pool["player_positions"], position)
    n_pool, n_pos = len(pool), int(pos_ok.sum())

    def select(v, a):
        return pool[pos_ok & (pool["age"] <= a) & (pool["value_eur"] <= v)]

    log = []

    def note(stage, rnd, v, a, n):
        log.append({"tahap": stage, "ronde": rnd, "max_value_eur": float(v),
                    "max_age": float(a), "n_kandidat": int(n)})

    v, a = float(max_value), float(max_age)
    out = select(v, a)
    note("awal", 0, v, a, len(out))

    if out.empty:
        for r in range(1, value_rounds + 1):
            v *= 1 + value_pct
            out = select(v, a)
            note("relaksasi nilai pasar", r, v, a, len(out))
            if not out.empty:
                break
    if out.empty:
        for r in range(1, age_rounds + 1):
            a += age_years
            out = select(v, a)
            note("relaksasi usia", r, v, a, len(out))
            if not out.empty:
                break

    if out.empty:
        msg = ("Tidak ada kandidat pada klaster yang sama dengan posisi yang diminta, "
               "meskipun semua relaksasi telah dijalankan.")
        if n_pos == 0:
            msg = (f"Tidak ada pemain berposisi {position} pada klaster gaya bermain yang sama "
                   "dengan target.")
        return KBFResult(out, v, a, log, "failed", n_pool, n_pos, msg)

    status = "ok" if len(log) == 1 else "relaxed"
    return KBFResult(out, v, a, log, status, n_pool, n_pos, "")
