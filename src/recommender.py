"""Orkestrasi: pemain target -> klaster DGMM -> KBF -> peringkat Cosine Similarity."""
from __future__ import annotations

import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src import preprocessing as pp
from src.clustering import features_for, remove_level, standardize
from src.kbf import run_kbf
from src.similarity import cosine

OUT_COLS = ["player_id", "short_name", "club_name", "primary_position", "player_positions",
            "age", "overall", "potential", "value_eur", "wage_eur",
            "cluster_name", "cluster_prob"]


def _norm(text: str) -> str:
    """Huruf kecil dan tanpa aksen, agar 'Mbappe' cocok dengan 'Mbappé'."""
    t = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


@dataclass
class Recommendation:
    status: str                         # ok | relaxed | failed | not_found
    message: str = ""
    target: dict = field(default_factory=dict)
    candidates: pd.DataFrame = field(default_factory=pd.DataFrame)
    criteria: dict = field(default_factory=dict)
    relax_log: list = field(default_factory=list)
    pool_size: int = 0
    sim_mode: str = ""


class Recommender:
    """Mesin rekomendasi pemain berbasis klaster DGMM, KBF, dan kemiripan kosinus."""

    def __init__(self, df: pd.DataFrame | None = None, clusters: pd.DataFrame | None = None,
                 sim_mode: str = config.SIM_MODE):
        """Muat data pemain dan klaster, lalu bangun ruang kemiripan per kelompok posisi.

        Catatan standardisasi ruang kemiripan: `standardize(raw)` dan `remove_level(Z)`
        dihitung memakai seluruh pemain pada kelompok posisi (bukan data latih saja).
        Berbeda dengan tahap klasterisasi (`src/clustering.py`), tahap ini tidak melatih
        model parameterik sehingga tidak menimbulkan kebocoran pelatihan; seluruh pemain
        di kelompok berfungsi sebagai ruang kandidat pembanding kosinus yang seragam.
        """
        df = pp.load_clean() if df is None else df
        clusters = pd.read_pickle(config.CLUSTERS_PATH) if clusters is None else clusters
        if sim_mode not in config.SIM_MODES:
            raise ValueError(f"sim_mode harus salah satu dari {config.SIM_MODES}")
        self.sim_mode = sim_mode

        keep = ["player_id", "cluster", "cluster_id", "cluster_name", "cluster_prob"]
        players = df.merge(clusters[keep], on="player_id", how="inner")
        self.groups, self.spaces = {}, {}
        for g in config.POSITION_ORDER:
            G = players[players["position_group"] == g].reset_index(drop=True)
            attrs = features_for(g)
            raw = G[attrs].to_numpy(float)
            Z, _, _ = standardize(raw)
            Zrel, _ = remove_level(Z)
            self.groups[g] = G
            self.spaces[g] = {"centered": Z, "relative": Zrel, "raw": raw}
        self.players = players
        self._loc = {int(pid): (g, i) for g, G in self.groups.items()
                     for i, pid in enumerate(G["player_id"])}
        self._search_key = (players["short_name"].map(_norm) + "|" + players["long_name"].map(_norm))

    # ------------------------------------------------------------------ pencarian
    def search(self, query: str, limit: int = config.SEARCH_LIMIT) -> pd.DataFrame:
        """Pencarian nama (min. 2 karakter, abaikan kapital dan aksen), overall tertinggi dulu."""
        q = _norm(query).strip()
        if len(q) < config.SEARCH_MIN_CHARS:
            return self.players.iloc[0:0][["player_id", "short_name", "club_name",
                                           "primary_position", "overall"]]
        hit = self.players[self._search_key.str.contains(q, regex=False)]
        return (hit.sort_values("overall", ascending=False).head(limit)
                [["player_id", "short_name", "club_name", "primary_position", "overall"]])

    # ------------------------------------------------------------------ rekomendasi
    def recommend(self, player_id: int, position: str | None = None,
                  max_age: float | None = None, max_value_eur: float | None = None,
                  top_n: int = 5, sim_mode: str | None = None) -> Recommendation:
        mode = sim_mode or self.sim_mode
        if mode not in config.SIM_MODES:
            raise ValueError(f"sim_mode harus salah satu dari {config.SIM_MODES}")
        if int(player_id) not in self._loc:
            return Recommendation("not_found", "Pemain target tidak ditemukan.")

        g, i = self._loc[int(player_id)]
        G = self.groups[g]
        t = G.iloc[i]
        position = position or t["primary_position"]
        max_age = t["age"] + config.DEFAULT_AGE_MARGIN if max_age is None else max_age
        max_value_eur = (t["value_eur"] * config.DEFAULT_VALUE_FACTOR
                         if max_value_eur is None else max_value_eur)
        criteria = {"position": position, "max_age": float(max_age),
                    "max_value_eur": float(max_value_eur), "top_n": int(top_n), "sim_mode": mode}

        same = (G["cluster"] == t["cluster"]).to_numpy().copy()
        same[i] = False                                   # target bukan kandidat
        pool = G[same]
        kbf = run_kbf(pool, position, max_age, max_value_eur)
        criteria.update({"max_age_used": kbf.max_age_used, "max_value_eur_used": kbf.max_value_used})
        target = {c: (t[c].item() if hasattr(t[c], "item") else t[c]) for c in OUT_COLS}

        if kbf.status == "failed":
            return Recommendation("failed", kbf.message, target, pd.DataFrame(), criteria,
                                  kbf.relax_log, kbf.n_pool, mode)

        S = self.spaces[g][mode]
        rows = kbf.candidates.index.to_numpy()
        sim = cosine(S[i], S[rows])
        cand = kbf.candidates[OUT_COLS].copy()
        cand["similarity"] = sim
        cand = cand.sort_values("similarity", ascending=False, kind="mergesort").head(top_n)
        cand.insert(0, "rank", range(1, len(cand) + 1))
        return Recommendation(kbf.status, "", target, cand.reset_index(drop=True), criteria,
                              kbf.relax_log, kbf.n_pool, mode)
