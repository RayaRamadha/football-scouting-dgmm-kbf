import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.clustering import (dims_for, features_for, name_clusters, pretty_attr,
                            remove_level, standardize)
from src.cluster_selection import merge_small_clusters, min_cluster_size
from src.features import GK_ATTRS, NON_GK_ATTRS


def test_features_and_dims_per_group():
    assert features_for("GK") == GK_ATTRS and len(GK_ATTRS) == 6
    assert features_for("Forward") == NON_GK_ATTRS
    assert dims_for("GK") == (config.GK_R1, config.GK_R2)
    assert dims_for("Defender") == (config.R1, config.R2)
    # syarat DGMM: p > r1 > r2 (setelah ipsatisasi dimensi p-1)
    assert len(NON_GK_ATTRS) - 1 > config.R1 > config.R2
    assert len(GK_ATTRS) - 1 > config.GK_R1 > config.GK_R2


def test_standardize_zero_mean_unit_sd_and_constant_column():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 3, (100, 4))
    X[:, 2] = 7.0                                    # kolom konstan tidak boleh membuat NaN
    Z, mu, sd = standardize(X)
    assert np.isfinite(Z).all()
    assert np.allclose(Z[:, [0, 1, 3]].mean(0), 0, atol=1e-9)
    assert np.allclose(Z[:, [0, 1, 3]].std(0), 1, atol=1e-9)
    assert np.allclose(Z[:, 2], 0)


def test_remove_level_rows_sum_zero_and_isometry():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(50, 6))
    Zr, Y = remove_level(Z)
    assert np.allclose(Zr.sum(1), 0)
    assert Y.shape == (50, 5)                         # dimensi p-1
    # proyeksi ke basis ortonormal tidak mengubah jarak antarpemain
    d_before = np.linalg.norm(Zr[0] - Zr[1])
    d_after = np.linalg.norm(Y[0] - Y[1])
    assert abs(d_before - d_after) < 1e-9


def test_remove_level_makes_uniformly_better_player_identical():
    """Pemain B = pemain A + 10 di semua atribut -> profil relatif harus sama."""
    a = np.array([[1.0, -2.0, 0.5, 3.0]])
    Zr, _ = remove_level(np.vstack([a, a + 10]))
    assert np.allclose(Zr[0], Zr[1])


def test_pretty_attr():
    assert pretty_attr("movement_sprint_speed") == "Sprint Speed"


def test_name_clusters_unique_and_complete():
    rng = np.random.default_rng(2)
    attrs = [f"cat_attr{i}" for i in range(8)]
    labels = rng.integers(0, 4, 400)
    Z = rng.normal(size=(400, 8))
    for c in range(4):                                # beri tiap klaster atribut menonjol sendiri
        Z[labels == c, c] += 3
    names = name_clusters(Z, labels, attrs)
    assert set(names) == {0, 1, 2, 3}
    assert len(set(names.values())) == 4              # nama unik
    assert "Attr0" in names[0]


def test_min_cluster_size_rule():
    assert min_cluster_size(100) == config.MIN_CLUSTER_ABS
    n = 10_000
    assert min_cluster_size(n) == int(np.ceil(config.MIN_CLUSTER_FRAC * n))


def test_merge_small_clusters_removes_tiny_and_renumbers():
    n = 300
    P = np.zeros((n, 3))
    P[:140, 0] = 1.0
    P[140:290, 1] = 1.0
    P[290:, 2] = 1.0                                  # klaster kecil: 10 pemain
    labels, P2, mapping = merge_small_clusters(P, min_size=50)
    assert set(np.unique(labels)) == {0, 1}
    assert P2.shape == (n, 2)
    assert 2 not in mapping
    assert np.bincount(labels).min() >= 50
    assert np.allclose(P2.sum(1), 1.0)                # peluang dipindahkan, bukan hilang


def test_merge_small_clusters_noop_when_all_large():
    P = np.zeros((200, 2))
    P[:100, 0] = 1.0
    P[100:, 1] = 1.0
    labels, P2, mapping = merge_small_clusters(P, min_size=50)
    assert np.array_equal(labels, np.r_[np.zeros(100, int), np.ones(100, int)])
    assert mapping == {0: 0, 1: 1}


# ------------------------------------------------------------------ rencana penggabungan klaster
def test_apply_merge_reproduces_training_labels():
    """Menerapkan rencana penggabungan pada proba yang sama harus memberi label identik."""
    from src.cluster_selection import apply_merge
    rng = np.random.default_rng(0)
    P = rng.dirichlet(np.ones(6) * 0.3, size=400)
    P[:, 5] *= 0.02                                   # klaster 5 praktis kosong -> dibuang
    P /= P.sum(1, keepdims=True)
    lab, Pn, mapping, removed = merge_small_clusters(P, 40, return_removed=True)
    lab2, Pn2 = apply_merge(P, removed)
    assert removed, "uji ini butuh minimal satu klaster yang dibuang"
    assert np.array_equal(lab, lab2)
    assert np.allclose(Pn, Pn2)


def test_apply_merge_noop_without_removed():
    from src.cluster_selection import apply_merge
    P = np.eye(3)[np.arange(30) % 3]
    lab, Pn = apply_merge(P, [])
    assert np.array_equal(lab, np.arange(30) % 3) and Pn.shape == (30, 3)


# ------------------------------------------------------------------ pelatihan dengan split
def _gk_frame(n=420, seed=0):
    import pandas as pd
    from src.features import GK_ATTRS
    rng = np.random.default_rng(seed)
    c = rng.integers(0, 2, n)
    X = rng.normal(60, 6, (n, len(GK_ATTRS)))
    X[:, :3] += np.where(c == 0, 12, -12)[:, None]
    d = pd.DataFrame(X, columns=GK_ATTRS)
    d["player_id"] = np.arange(n)
    d["position_group"] = "GK"
    d["primary_position"] = "GK"
    return d


def test_split_matrix_scaler_uses_training_statistics_only():
    from src.clustering import split_matrix
    d = _gk_frame()
    sm = split_matrix(d, "GK")
    tr, te = sm["idx_tr"], sm["idx_te"]
    assert len(tr) == 336 and len(te) == 84
    Xtr = d.iloc[tr][sm["attrs"]].to_numpy(float)
    assert np.allclose(sm["mu"], Xtr.mean(0)) and np.allclose(sm["sd"], Xtr.std(0))
    # bila data uji ikut menentukan mu, nilainya akan berbeda
    assert not np.allclose(sm["mu"], d[sm["attrs"]].to_numpy(float).mean(0))


def test_train_group_fits_on_train_only_and_labels_everyone():
    from src.clustering import to_frame, train_group
    d = _gk_frame()
    res = train_group(d, "GK", verbose=False, k1_list=[2], max_iter=20)
    tr, te = res["idx_tr"], res["idx_te"]
    assert set(tr).isdisjoint(te) and len(tr) + len(te) == len(d)
    # model dilatih hanya pada data latih
    assert res["model"].p_ == res["Y"].shape[1]
    assert len(res["labels"]) == len(d)                      # semua pemain punya klaster
    n_k = len(res["names"])
    assert set(np.unique(res["labels"])) <= set(range(n_k))  # label uji memakai klaster latih
    assert (res["proba"].max(1) > 0).all()
    f = to_frame(res)
    assert f["split"].value_counts().to_dict() == {"train": len(tr), "test": len(te)}
    assert f["player_id"].is_unique


def test_train_group_test_players_do_not_change_model():
    """Mengubah data uji tidak boleh mengubah parameter model (data uji tidak ikut melatih)."""
    from src.clustering import split_matrix, train_group
    d = _gk_frame()
    te = split_matrix(d, "GK")["idx_te"]
    d2 = d.copy()
    cols = split_matrix(d, "GK")["attrs"]
    d2.loc[te, cols] = d2.loc[te, cols] + 25                 # ubah hanya pemain uji
    a = train_group(d, "GK", verbose=False, k1_list=[2], max_iter=20)
    b = train_group(d2, "GK", verbose=False, k1_list=[2], max_iter=20)
    assert np.allclose(a["model"].eta1, b["model"].eta1)
    assert np.allclose(a["mu"], b["mu"]) and np.allclose(a["sd"], b["sd"])
    assert np.array_equal(a["labels"][a["idx_tr"]], b["labels"][b["idx_tr"]])
