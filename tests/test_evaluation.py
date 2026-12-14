import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.dgmm import make_dgmm
from src.evaluation import (
    build_eval_summary,
    dgmm_by_k1,
    eval_dgmm,
    kbf_magnitude_effect,
    mean_pairwise_ari,
    stability_best_of_n,
)
from src.features import GK_ATTRS, NON_GK_ATTRS
from src.recommender import Recommender


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    Y = np.vstack([rng.normal(-3, .6, (300, 8)), rng.normal(3, .6, (300, 8))])
    rng.shuffle(Y)
    return Y[:480], Y[480:]


def test_eval_dgmm_columns_and_sanity():
    tr, te = _blobs()
    out = eval_dgmm(tr, te, ref_te=np.zeros(len(te), int), k1=2, k2=1, r1=4, r2=2,
                    min_size=20, seeds=[1, 2])
    for k in ("LL_latih", "LL_uji", "gap", "silhouette_uji", "prob_uji", "stabilitas_ARI_uji",
              "selisih_sebaran", "pct_prob_rendah_uji"):
        assert k in out and np.isfinite(out[k])
    assert out["silhouette_uji"] > 0.3                       # dua gerombol jelas terpisah
    assert out["stabilitas_ARI_uji"] > 0.9
    assert 0 < out["prob_uji"] <= 1
    assert out["gap"] == out["LL_latih"] - out["LL_uji"]


def test_eval_dgmm_does_not_use_test_data_for_fitting():
    """Mengubah data uji tidak boleh mengubah LL data latih (model dilatih pada data latih saja)."""
    tr, te = _blobs()
    a = eval_dgmm(tr, te, np.zeros(len(te), int), 2, 1, 4, 2, 20, [1])
    b = eval_dgmm(tr, te + 5.0, np.zeros(len(te), int), 2, 1, 4, 2, 20, [1])
    assert a["LL_latih"] == b["LL_latih"]
    assert b["LL_uji"] < a["LL_uji"]                         # data uji yang bergeser lebih sulit dijelaskan


def test_dgmm_by_k1_returns_one_row_per_k1():
    tr, te = _blobs()
    t = dgmm_by_k1(tr, te, [2, 3], k2=1, r1=4, r2=2, seeds=[1, 2])
    assert t["k1"].tolist() == [2, 3] and t["k"].tolist() == [2, 3]
    assert np.isfinite(t[["LL_latih", "LL_uji", "gap"]].to_numpy()).all()


def test_mean_pairwise_ari_identical_and_single():
    a = np.array([0, 0, 1, 1, 2, 2])
    assert mean_pairwise_ari([a, a, a]) == 1.0
    assert mean_pairwise_ari([a, np.array([1, 1, 0, 0, 2, 2])]) == 1.0   # permutasi label tidak berpengaruh


def test_stability_best_of_n_bounds():
    tr, te = _blobs()
    ari = stability_best_of_n(tr, te, k1=2, k2=1, r1=4, r2=2, min_size=20,
                              n_runs=2, n_init=2, base_seed=1)
    assert -1.0 <= ari <= 1.0
    assert ari > 0.8


def _synthetic_recommender(seed=0):
    rng = np.random.default_rng(seed)
    rows, clusters = [], []
    pid = 1
    for group, attrs, pos in (("Forward", NON_GK_ATTRS, "ST"),
                              ("Midfielder", NON_GK_ATTRS, "CM"),
                              ("Defender", NON_GK_ATTRS, "CB"),
                              ("GK", GK_ATTRS, "GK")):
        for i in range(40):
            c = 0 if i < 20 else 1
            vals = rng.normal(65, 6, len(attrs))
            vals[: len(attrs) // 2] += 12 if c == 0 else -12
            row = {a: float(v) for a, v in zip(attrs, vals)}
            row.update(
                player_id=pid, short_name=f"P{pid}", long_name=f"Player {pid}",
                club_name="FC Test", player_positions=pos, primary_position=pos,
                position_group=group, age=int(rng.integers(19, 32)),
                overall=int(rng.integers(55, 92)), potential=82,
                value_eur=float(rng.integers(1, 20)) * 1e6, wage_eur=1e4,
            )
            rows.append(row)
            clusters.append({
                "player_id": pid, "position_group": group, "split": "train" if i < 32 else "test",
                "cluster": c, "cluster_id": f"{group}-{c}", "cluster_name": f"Style {c}",
                "cluster_prob": 0.9,
            })
            pid += 1
    df = pd.DataFrame(rows)
    cl = pd.DataFrame(clusters)
    return df, cl, Recommender(df=df, clusters=cl)


def test_kbf_magnitude_effect_scenarios_and_columns():
    df, _, rec = _synthetic_recommender()
    ids = {g: rec.groups[g]["player_id"].to_numpy()[:10] for g in config.POSITION_ORDER}
    out = kbf_magnitude_effect(rec, ids, top_n=5)
    expected_cols = [
        "kelompok", "skenario", "skor_kosinus_top1",
        "selisih_overall_rata2", "kandidat_lebih_lemah_>10", "kueri_tanpa_hasil",
    ]
    assert list(out.columns) == expected_cols
    assert len(out) == 4 * 3
    assert set(out["kelompok"]) == set(config.POSITION_ORDER)
    assert out["kueri_tanpa_hasil"].ge(0).all()


def test_build_eval_summary_columns_and_cache_values():
    df, cl, rec = _synthetic_recommender()
    sm = {}
    models = {}
    for g in ("GK",):
        G = df[df["position_group"] == g].reset_index(drop=True)
        attrs = GK_ATTRS
        Y = G[attrs].to_numpy(float)[:, :-1]
        tr = np.arange(32)
        te = np.arange(32, 40)
        sm[g] = {"g": G, "Y": Y, "idx_tr": tr, "idx_te": te}
        models[g] = make_dgmm(k1=2, k2=1, r1=3, r2=1, seed=1, max_iter=15).fit(Y[tr])

    out = build_eval_summary(
        rec, cl, sm, models_by_group=models,
        ids_by_group={"GK": sm["GK"]["g"]["player_id"].to_numpy()[sm["GK"]["idx_te"]]},
        seeds=(1, 2), n_init_best=2, top_k_neighbor=3, top_n_overlap=3,
    )
    expected_cols = [
        "kelompok", "k", "klaster_akhir", "silhouette", "ARI_vs_posisi",
        "terkecil_akhir", "stabilitas_ARI (satu latih)", "stabilitas_ARI (best-of-3)",
        "tetangga_sama_klaster (kali acak)", "overlap@5 klaster vs semua",
    ]
    assert list(out.columns) == expected_cols
    assert int(out.loc[0, "k"]) == int(models["GK"].K)
    assert int(out.loc[0, "klaster_akhir"]) == 2
