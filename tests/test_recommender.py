"""Tes Recommender dengan data sintetis kecil (tidak memerlukan fc26.csv atau cache)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.features import GK_ATTRS, NON_GK_ATTRS
from src.recommender import Recommender


def _make(n_fw=60, n_gk=20, seed=0):
    rng = np.random.default_rng(seed)
    rows, clusters = [], []
    pid = 1
    for group, n, attrs, pos in (("Forward", n_fw, NON_GK_ATTRS, "ST"),
                                 ("GK", n_gk, GK_ATTRS, "GK")):
        half = n // 2
        for i in range(n):
            c = 0 if i < half else 1
            base = rng.normal(60, 5, len(attrs))
            base[: len(attrs) // 2] += 15 if c == 0 else -15      # dua gaya berbeda
            row = {a: float(v) for a, v in zip(attrs, base)}
            row.update(player_id=pid, short_name=f"Pemain {pid}", long_name=f"Pemain Ñandú {pid}",
                       club_name="FC Uji", player_positions=pos, primary_position=pos,
                       position_group=group, age=int(rng.integers(18, 34)),
                       overall=int(rng.integers(60, 90)), potential=80,
                       value_eur=float(rng.integers(1, 20)) * 1e6, wage_eur=1e4)
            rows.append(row)
            clusters.append({"player_id": pid, "position_group": group, "cluster": c,
                             "cluster_id": f"{group}-{c}", "cluster_name": f"Gaya {c}",
                             "cluster_prob": 0.9})
            pid += 1
    return pd.DataFrame(rows), pd.DataFrame(clusters)


@pytest.fixture(scope="module")
def rec():
    df, cl = _make()
    # kelompok lain tidak ada di data uji; Recommender mengiterasi seluruh POSITION_ORDER
    for g, attrs, pos in (("Midfielder", NON_GK_ATTRS, "CM"), ("Defender", NON_GK_ATTRS, "CB")):
        extra = df[df["position_group"] == "Forward"].head(10).copy()
        extra["position_group"], extra["player_positions"], extra["primary_position"] = g, pos, pos
        extra["player_id"] += 1000 if g == "Midfielder" else 2000
        df = pd.concat([df, extra], ignore_index=True)
        cl = pd.concat([cl, pd.DataFrame({
            "player_id": extra["player_id"], "position_group": g, "cluster": 0,
            "cluster_id": f"{g}-0", "cluster_name": "Gaya 0", "cluster_prob": 0.9})],
            ignore_index=True)
    return Recommender(df=df, clusters=cl)


def test_unknown_player_not_found(rec):
    assert rec.recommend(999_999).status == "not_found"


def test_search_ignores_case_and_accents(rec):
    assert len(rec.search("NANDU")) > 0
    assert len(rec.search("ñandú")) > 0
    assert rec.search("a").empty                       # kurang dari SEARCH_MIN_CHARS


def test_search_limit_and_sorted_by_overall(rec):
    r = rec.search("Pemain")
    assert len(r) <= config.SEARCH_LIMIT
    assert r["overall"].is_monotonic_decreasing


def test_candidates_same_cluster_same_position_excluding_target(rec):
    target = 1                                          # klaster 0, Forward
    r = rec.recommend(target, max_age=40, max_value_eur=1e9, top_n=5)
    assert r.status in ("ok", "relaxed")
    g, i = rec._loc[target]
    G = rec.groups[g].set_index("player_id")
    assert target not in r.candidates["player_id"].tolist()
    assert (G.loc[r.candidates["player_id"], "cluster"] == G.loc[target, "cluster"]).all()
    assert (G.loc[r.candidates["player_id"], "primary_position"] == "ST").all()


def test_ranking_sorted_by_similarity_and_top_n(rec):
    r = rec.recommend(1, max_age=40, max_value_eur=1e9, top_n=3)
    assert len(r.candidates) == 3
    assert r.candidates["similarity"].is_monotonic_decreasing
    assert r.candidates["rank"].tolist() == [1, 2, 3]
    assert r.candidates["similarity"].between(-1.0001, 1.0001).all()


def test_constraints_respected_without_relaxation(rec):
    r = rec.recommend(1, max_age=40, max_value_eur=8e6, top_n=10)
    if r.status == "ok":
        assert (r.candidates["age"] <= 40).all()
        assert (r.candidates["value_eur"] <= 8e6).all()


def test_impossible_constraints_relax_then_fail(rec):
    r = rec.recommend(1, max_age=1, max_value_eur=1.0, top_n=5)
    assert r.status == "failed"
    assert r.candidates.empty
    assert any(step["tahap"] == "relaksasi usia" for step in r.relax_log)


def test_missing_position_in_cluster_fails_without_relaxing_position(rec):
    r = rec.recommend(1, position="CB", max_age=40, max_value_eur=1e9)
    assert r.status == "failed"
    assert "CB" in r.message


def test_invalid_sim_mode_rejected(rec):
    with pytest.raises(ValueError):
        rec.recommend(1, sim_mode="euclid")


def test_all_modes_return_results(rec):
    for mode in config.SIM_MODES:
        r = rec.recommend(1, max_age=40, max_value_eur=1e9, sim_mode=mode)
        assert r.status in ("ok", "relaxed") and r.sim_mode == mode


def test_same_style_ranks_above_opposite_style_when_pool_allows(rec):
    """Pemain gaya 0 harus lebih mirip dengan sesama gaya 0 daripada gaya 1 (ruang centered)."""
    g = "Forward"
    S = rec.spaces[g]["centered"]
    G = rec.groups[g]
    from src.similarity import cosine
    t = 0
    sim = cosine(S[t], S)
    same = (G["cluster"] == G.loc[t, "cluster"]).to_numpy().copy()
    same[t] = False
    assert sim[same].mean() > sim[~same & (np.arange(len(G)) != t)].mean()


def test_target_never_recommended_to_itself_across_players(rec):
    for pid in rec.groups["Forward"]["player_id"].head(10):
        r = rec.recommend(int(pid), max_age=40, max_value_eur=1e9, top_n=5)
        if not r.candidates.empty:
            assert int(pid) not in r.candidates["player_id"].tolist()
