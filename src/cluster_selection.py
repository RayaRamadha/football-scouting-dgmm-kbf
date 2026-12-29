"""Pemilihan (k1, k2) DGMM lewat konsensus peringkat BIC dan Silhouette (Subbab 3.7.5)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.dgmm import make_dgmm


def min_cluster_size(n: int) -> int:
    """Ukuran klaster minimum: max(MIN_CLUSTER_ABS, MIN_CLUSTER_FRAC x N)."""
    return int(max(config.MIN_CLUSTER_ABS, np.ceil(config.MIN_CLUSTER_FRAC * n)))


def _merge_loop(proba: np.ndarray, min_size: int):
    P = proba.copy()
    alive = list(range(P.shape[1]))
    removed = []
    while len(alive) > 1:
        lab = P[:, alive].argmax(1)
        sizes = np.bincount(lab, minlength=len(alive))
        j = int(sizes.argmin())
        if sizes[j] >= min_size:
            break
        c = alive[j]
        rest = [a for a in alive if a != c]
        tgt = np.array(rest)[P[:, rest].argmax(1)]
        P[np.arange(len(P)), tgt] += P[:, c]
        P[:, c] = 0.0
        alive = rest
        removed.append(c)
    return P, alive, removed


def merge_small_clusters(proba: np.ndarray, min_size: int, return_removed: bool = False):
    """Gabungkan klaster kecil secara soft.

    Klaster terkecil di bawah `min_size` dihapus; peluang posterior tiap pemain pada klaster itu
    dipindahkan ke klaster lain yang paling mungkin bagi pemain tersebut. Diulang sampai semua
    klaster >= min_size. Label akhir dinomori ulang 0..K-1.

    Return: (labels, proba_baru, pemetaan_label_lama_ke_baru); dengan `return_removed=True`
    ditambah daftar klaster yang dibuang berurutan (rencana penggabungan untuk data baru).
    """
    P, alive, removed = _merge_loop(proba, min_size)
    labels = P[:, alive].argmax(1)
    mapping = {old: new for new, old in enumerate(alive)}
    out = (labels, P[:, alive], mapping)
    return out + (removed,) if return_removed else out


def apply_merge(proba: np.ndarray, removed: list):
    """Terapkan rencana penggabungan hasil data latih pada peluang posterior data baru (data uji).

    Urutan pembuangan sama dengan saat pelatihan, sehingga hasilnya konsisten.
    Return: (labels, proba_baru) dengan penomoran klaster seperti pada data latih.
    """
    P = proba.copy()
    alive = list(range(P.shape[1]))
    for c in removed:
        rest = [a for a in alive if a != c]
        tgt = np.array(rest)[P[:, rest].argmax(1)]
        P[np.arange(len(P)), tgt] += P[:, c]
        P[:, c] = 0.0
        alive = rest
    return P[:, alive].argmax(1), P[:, alive]


def silhouette_sampled(Y, labels, max_samples=config.SILHOUETTE_MAX_SAMPLES, seed=config.SEED):
    """Silhouette pada ruang masukan DGMM, maksimum `max_samples` sampel acak."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Y), size=min(max_samples, len(Y)), replace=False)
    if len(np.unique(labels[idx])) < 2:
        return float("nan")
    return float(silhouette_score(Y[idx], labels[idx]))


def select_model(Y, ref_labels=None, k1_list=config.K1_CANDIDATES, k2=config.K2,
                 r1=config.R1, r2=config.R2, seed=config.SEED, verbose=True,
                 min_size=None, **dgmm_kw):
    """Latih DGMM untuk tiap k1, lalu pilih konfigurasi dengan jumlah peringkat terkecil.

    Peringkat: BIC (terendah terbaik) + Silhouette (tertinggi terbaik); seri dipecah dengan
    BIC terendah. Silhouette dan ARI dihitung pada partisi akhir (setelah klaster kecil
    digabung). `ref_labels` (mis. posisi utama) dipakai untuk ARI.

    Return: (model_terpilih, tabel_hasil, dict_semua_model)
    """
    min_size = min_cluster_size(len(Y)) if min_size is None else min_size
    rows, models = [], {}
    for k1 in k1_list:
        m = make_dgmm(k1=k1, k2=k2, r1=r1, r2=r2, seed=seed, **dgmm_kw).fit(Y)
        raw_sizes = np.bincount(m.predict(Y))
        lab, _, _ = merge_small_clusters(m.predict_proba(Y), min_size)
        sizes = np.bincount(lab)
        rows.append({
            "k1": k1, "k2": k2, "k": k1 * k2,
            "klaster_awal": m.n_clusters_,
            "klaster_akhir": len(sizes),
            "iterasi": m.n_iter_,
            "konvergen": bool(m.converged_),
            "loglik": m.loglik_,
            "n_param": m.n_params(Y.shape[1]),
            "BIC": m.bic(Y),
            "silhouette": silhouette_sampled(Y, lab, seed=seed),
            "ARI_vs_posisi": (adjusted_rand_score(ref_labels, lab)
                              if ref_labels is not None else np.nan),
            "terkecil_awal": int(raw_sizes.min()),
            "terkecil_akhir": int(sizes.min()),
        })
        models[k1] = m
        if verbose:
            r = rows[-1]
            print(f"  k1={k1} k={r['k']:>2}  klaster {r['klaster_awal']:>2}->{r['klaster_akhir']:>2}  "
                  f"BIC={r['BIC']:,.0f}  sil={r['silhouette']:.3f}  iter={r['iterasi']}")

    tab = pd.DataFrame(rows)
    tab["rank_BIC"] = tab["BIC"].rank(method="min")
    tab["rank_sil"] = tab["silhouette"].fillna(-1).rank(ascending=False, method="min")
    tab["rank_total"] = tab["rank_BIC"] + tab["rank_sil"]
    best = tab.sort_values(["rank_total", "BIC"]).iloc[0]["k1"]
    tab["terpilih"] = tab["k1"] == best
    return models[int(best)], tab, models
