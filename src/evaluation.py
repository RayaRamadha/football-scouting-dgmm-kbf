"""Evaluasi DGMM pada data uji (pembagian latih/uji dilakukan di tahap pemodelan, notebook 03)."""
from __future__ import annotations

import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.cluster_selection import apply_merge, merge_small_clusters, min_cluster_size, silhouette_sampled
from src.dgmm import make_dgmm
from src.similarity import cosine


def mean_pairwise_ari(label_list) -> float:
    pairs = list(itertools.combinations(range(len(label_list)), 2))
    if not pairs:                                    # satu seed: tidak ada pasangan
        return float("nan")
    return float(np.mean([adjusted_rand_score(label_list[i], label_list[j]) for i, j in pairs]))


# ------------------------------------------------------------------ rekomendasi
def neighbor_consistency(R, ids_by_group: dict, top_k: int = 10, space: str = "centered") -> pd.DataFrame:
    """Berapa persen tetangga terdekat (kosinus, seluruh pemain sekelompok posisi) yang berada di
    klaster yang sama dengan target? Dibandingkan dengan harapan acak (ukuran klaster / N)."""
    rows = []
    for g, ids in ids_by_group.items():
        G, S = R.groups[g], R.spaces[g][space]
        idx = {int(p): i for i, p in enumerate(G["player_id"])}
        cl = G["cluster"].to_numpy()
        sizes = pd.Series(cl).value_counts()
        obs, exp = [], []
        for pid in ids:
            i = idx[int(pid)]
            sim = cosine(S[i], S)
            sim[i] = -np.inf
            nn = np.argsort(-sim)[:top_k]
            obs.append(np.mean(cl[nn] == cl[i]))
            exp.append((sizes[cl[i]] - 1) / (len(G) - 1))
        rows.append({"kelompok": g, "tetangga_sama_klaster": np.mean(obs),
                     "harapan_acak": np.mean(exp), "kali_lipat": np.mean(obs) / np.mean(exp)})
    return pd.DataFrame(rows).set_index("kelompok")


def cluster_filter_effect(R, ids_by_group: dict, top_n: int = 5) -> pd.DataFrame:
    """Efek filter klaster: bandingkan Top-N dari pool klaster vs pool seluruh kelompok posisi,
    dengan kendala KBF bawaan yang sama."""
    from src.kbf import run_kbf
    rows = []
    for g, ids in ids_by_group.items():
        G, S = R.groups[g], R.spaces[g]["centered"]
        idx = {int(p): i for i, p in enumerate(G["player_id"])}
        ov, sc_c, sc_a, same = [], [], [], []
        for pid in ids:
            i = idx[int(pid)]
            t = G.iloc[i]
            age = t["age"] + config.DEFAULT_AGE_MARGIN
            val = t["value_eur"] * config.DEFAULT_VALUE_FACTOR
            res = {}
            for name, mask in (("klaster", (G["cluster"] == t["cluster"]).to_numpy().copy()),
                               ("semua", np.ones(len(G), bool))):
                mask[i] = False
                kb = run_kbf(G[mask], t["primary_position"], age, val)
                if kb.status == "failed":
                    res[name] = None
                    continue
                rows_ix = kb.candidates.index.to_numpy()
                sim = cosine(S[i], S[rows_ix])
                o = np.argsort(-sim, kind="mergesort")[:top_n]
                res[name] = (set(rows_ix[o]), sim[o].mean())
            if res["klaster"] and res["semua"]:
                ov.append(len(res["klaster"][0] & res["semua"][0]) / top_n)
                sc_c.append(res["klaster"][1]); sc_a.append(res["semua"][1])
        rows.append({"kelompok": g, "overlap@5 (klaster vs semua)": np.mean(ov),
                     "sim_top5_klaster": np.mean(sc_c), "sim_top5_semua": np.mean(sc_a)})
    return pd.DataFrame(rows).set_index("kelompok")


# ------------------------------------------------------------------ evaluasi DGMM pada data uji
def _fit_dgmm(Y_tr, Y_te, seed, k1, k2, r1, r2, min_size):
    """Latih DGMM pada data latih; beri klaster pada data latih dan uji dengan rencana penggabungan yang sama."""
    m = make_dgmm(k1=k1, k2=k2, r1=r1, r2=r2, seed=seed).fit(Y_tr)
    lab_tr, P_tr, _, removed = merge_small_clusters(m.predict_proba(Y_tr), min_size, return_removed=True)
    lab_te, P_te = apply_merge(m.predict_proba(Y_te), removed)
    return m, lab_tr, P_tr, lab_te, P_te


def eval_dgmm(Y_tr, Y_te, ref_te, k1, k2, r1, r2, min_size, seeds, prob_threshold: float = 0.6) -> dict:
    """Evaluasi satu konfigurasi DGMM: dilatih pada data latih, dinilai pada data latih dan data uji.

    Dirata-rata pada beberapa seed (inisialisasi berbeda). Metrik:
      LL_latih/LL_uji/gap : log-likelihood per pemain dan selisihnya (gap kecil = tidak overfit)
      silhouette_*        : pemisahan klaster di ruang masukan
      prob_*              : rata-rata peluang klaster pemenang (keyakinan penugasan)
      pct_prob_rendah_*   : persen pemain dengan peluang < ambang (di perbatasan beberapa klaster)
      selisih_sebaran     : selisih maksimum persen pemain per klaster, uji - latih (poin persen)
      stabilitas_ARI_*    : rata-rata ARI antar seed pada label data latih / uji
      ARI_vs_posisi_uji   : kemiripan klaster dengan kode posisi utama (konteks, bukan target)
    """
    rows, labs_tr, labs_te = [], [], []
    for sd in seeds:
        m, ltr, Ptr, lte, Pte = _fit_dgmm(Y_tr, Y_te, sd, k1, k2, r1, r2, min_size)
        K = Ptr.shape[1]
        share_tr = np.bincount(ltr, minlength=K) / len(ltr)
        share_te = np.bincount(lte, minlength=K) / len(lte)
        pr_tr, pr_te = Ptr.max(1), Pte.max(1)
        rows.append({
            "klaster": K,
            "terkecil_latih": int(np.bincount(ltr).min()),
            "LL_latih": m.loglik(Y_tr) / len(Y_tr),
            "LL_uji": m.loglik(Y_te) / len(Y_te),
            "BIC_latih": m.bic(Y_tr),
            "n_param": m.n_params(Y_tr.shape[1]),
            "silhouette_latih": silhouette_sampled(Y_tr, ltr),
            "silhouette_uji": silhouette_sampled(Y_te, lte),
            "prob_latih": float(pr_tr.mean()),
            "prob_uji": float(pr_te.mean()),
            "pct_prob_rendah_latih": float((pr_tr < prob_threshold).mean() * 100),
            "pct_prob_rendah_uji": float((pr_te < prob_threshold).mean() * 100),
            "selisih_sebaran": float(np.abs(share_te - share_tr).max() * 100),
            "ARI_vs_posisi_uji": adjusted_rand_score(ref_te, lte),
        })
        labs_tr.append(ltr)
        labs_te.append(lte)
    out = pd.DataFrame(rows).mean().to_dict()
    out["gap"] = out["LL_latih"] - out["LL_uji"]
    out["LL_uji_sd"] = float(pd.DataFrame(rows)["LL_uji"].std())
    out["stabilitas_ARI_latih"] = mean_pairwise_ari(labs_tr)
    out["stabilitas_ARI_uji"] = mean_pairwise_ari(labs_te)
    return out


def dgmm_by_k1(Y_tr, Y_te, k1_list, k2, r1, r2, seeds) -> pd.DataFrame:
    """Log-likelihood latih/uji DGMM untuk tiap k1 (rata-rata antar seed).

    Dipakai untuk memeriksa apakah k1 yang dipilih lewat BIC dan Silhouette pada data latih
    juga yang terbaik pada data uji."""
    rows = []
    for k1 in k1_list:
        ll_tr, ll_te = [], []
        for sd in seeds:
            m = make_dgmm(k1=k1, k2=k2, r1=r1, r2=r2, seed=sd).fit(Y_tr)
            ll_tr.append(m.loglik(Y_tr) / len(Y_tr))
            ll_te.append(m.loglik(Y_te) / len(Y_te))
        rows.append({"k1": k1, "k": k1 * k2, "LL_latih": np.mean(ll_tr), "LL_uji": np.mean(ll_te),
                     "LL_uji_sd": np.std(ll_te, ddof=1), "gap": np.mean(ll_tr) - np.mean(ll_te),
                     "n_param": m.n_params(Y_tr.shape[1])})
    return pd.DataFrame(rows)


def stability_best_of_n(Y_tr, Y_te, k1: int, k2: int, r1: int, r2: int, min_size: int,
                        n_runs: int = 5, n_init: int = 3, base_seed: int = config.SEED) -> float:
    """Stabilitas ARI antar-percobaan pada data uji memakai skema best-of-N.

    Setiap percobaan melatih `n_init` model DGMM dengan seed berbeda pada data latih, memilih
    satu model dengan log-likelihood latih (`loglik_`) tertinggi, menerapkan rencana penggabungan
    klaster kecil ke data uji, lalu menghitung rata-rata ARI berpasangan antar-percobaan.
    """
    labs_te = []
    for run in range(n_runs):
        best_m = None
        for j in range(n_init):
            sd = base_seed + run * n_init + j
            cand = make_dgmm(k1=k1, k2=k2, r1=r1, r2=r2, seed=sd).fit(Y_tr)
            if best_m is None or cand.loglik_ > best_m.loglik_:
                best_m = cand
        _, _, _, removed = merge_small_clusters(best_m.predict_proba(Y_tr), min_size, return_removed=True)
        lte, _ = apply_merge(best_m.predict_proba(Y_te), removed)
        labs_te.append(lte)
    return mean_pairwise_ari(labs_te)


def _load_cached_models(groups) -> dict:
    models = {}
    for g in groups:
        with open(config.MODELS_DIR / f"{g}.pkl", "rb") as f:
            models[g] = pickle.load(f)["model"]
    return models


def build_eval_summary(R, clusters: pd.DataFrame, split_matrices: dict,
                       models_by_group: dict | None = None,
                       eval_df: pd.DataFrame | None = None,
                       ids_by_group: dict | None = None,
                       seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                       n_init_best: int = 3,
                       top_k_neighbor: int = 10,
                       top_n_overlap: int = 5) -> pd.DataFrame:
    """Susun tabel ringkasan evaluasi Bab 4 secara konsisten dari model dan cache terpilih.

    Definisi tiap kolom:
      - `kelompok`                       : kelompok posisi (Forward, Midfielder, Defender, GK).
      - `k`                              : jumlah jalur/komponen awal model terpilih di cache (`k1 * k2`).
      - `klaster_akhir`                  : jumlah klaster aktif pada `clusters` setelah penggabungan klaster kecil.
      - `silhouette`                     : skor Silhouette pada data latih (`split == "train"`) dari partisi model
                                           terpilih di cache (konsisten dengan `dgmm_selection.csv`).
      - `ARI_vs_posisi`                  : Adjusted Rand Index partisi model terpilih terhadap `primary_position`
                                           pada data latih (konsisten dengan `dgmm_selection.csv`).
      - `terkecil_akhir`                 : ukuran klaster terkecil pada data latih model terpilih.
      - `stabilitas_ARI (satu latih)`    : rata-rata ARI berpasangan pada data uji dari `len(seeds)` pelatihan
                                           tunggal (1 seed per pelatihan, memakai `k1, k2` model terpilih).
      - `stabilitas_ARI (best-of-3)`     : rata-rata ARI berpasangan pada data uji dari `len(seeds)` percobaan
                                           independen, masing-masing memilih `loglik_` latih tertinggi dari 3 seed.
      - `tetangga_sama_klaster (kali acak)`: rasio persentase `top_k_neighbor` tetangga kosinus terdekat (ruang
                                           `centered`, seluruh pemain kelompok) yang seklaster dengan target uji,
                                           dibagi harapan acak `(ukuran_klaster - 1) / (N - 1)`.
      - `overlap@5 klaster vs semua`     : rata-rata proporsi irisan Top-5 rekomendasi antara kolam klaster vs
                                           kolam seluruh kelompok posisi dengan kendala KBF bawaan yang sama
                                           pada sampel target data uji.
    """
    from src.clustering import dims_for

    groups = [g for g in config.POSITION_ORDER if g in split_matrices]
    if models_by_group is None:
        models_by_group = _load_cached_models(groups)

    if ids_by_group is None:
        rng = np.random.default_rng(config.SEED)
        ids_by_group = {}
        for g in groups:
            sm = split_matrices[g]
            pool_te = sm["g"]["player_id"].to_numpy()[sm["idx_te"]]
            ids_by_group[g] = rng.choice(pool_te, min(200, len(pool_te)), replace=False)

    nc = neighbor_consistency(R, ids_by_group, top_k=top_k_neighbor, space="centered")
    cf = cluster_filter_effect(R, ids_by_group, top_n=top_n_overlap)
    ev_map = eval_df.set_index("kelompok") if eval_df is not None else None
    cl_map = clusters.set_index("player_id")["cluster"]

    rows = []
    for g in groups:
        sm = split_matrices[g]
        tr, te = sm["idx_tr"], sm["idx_te"]
        Y_tr, Y_te = sm["Y"][tr], sm["Y"][te]
        ref_tr = sm["g"]["primary_position"].to_numpy()[tr]
        pids_tr = sm["g"]["player_id"].to_numpy()[tr]
        lab_tr = cl_map.loc[pids_tr].to_numpy(int)

        m = models_by_group[g]
        r1, r2 = dims_for(g)
        min_sz = min_cluster_size(len(tr))

        if ev_map is not None and g in ev_map.index:
            stab_single = float(ev_map.loc[g, "stabilitas_ARI_uji"])
        else:
            stab_single = float(eval_dgmm(
                Y_tr, Y_te, sm["g"]["primary_position"].to_numpy()[te],
                int(m.k1), int(m.k2), r1, r2, min_sz, list(seeds),
            )["stabilitas_ARI_uji"])

        stab_best3 = stability_best_of_n(
            Y_tr, Y_te, int(m.k1), int(m.k2), r1, r2, min_sz,
            n_runs=len(seeds), n_init=n_init_best, base_seed=int(seeds[0]),
        )

        n_clusters_active = int(clusters.loc[clusters["position_group"] == g, "cluster"].nunique())
        rows.append({
            "kelompok": g,
            "k": int(m.K),
            "klaster_akhir": n_clusters_active,
            "silhouette": round(silhouette_sampled(Y_tr, lab_tr, seed=config.SEED), 3),
            "ARI_vs_posisi": round(float(adjusted_rand_score(ref_tr, lab_tr)), 3),
            "terkecil_akhir": int(np.bincount(lab_tr).min()),
            "stabilitas_ARI (satu latih)": round(stab_single, 3),
            "stabilitas_ARI (best-of-3)": round(stab_best3, 3),
            "tetangga_sama_klaster (kali acak)": round(float(nc.loc[g, "kali_lipat"]), 3),
            "overlap@5 klaster vs semua": round(float(cf.loc[g, "overlap@5 (klaster vs semua)"]), 3),
        })
    return pd.DataFrame(rows)


def _eval_cosine_pool(G: pd.DataFrame, S: np.ndarray, idx_target: int, mask: np.ndarray, top_n: int):
    """Hitung skor kosinus Top-1, selisih overall mutlak rata-rata, dan proporsi >10 lebih lemah."""
    pool_ix = np.where(mask)[0]
    if len(pool_ix) == 0:
        return None
    sim = cosine(S[idx_target], S[pool_ix])
    order = np.argsort(-sim, kind="mergesort")[:top_n]
    chosen = pool_ix[order]
    delta = G["overall"].iloc[idx_target] - G["overall"].to_numpy()[chosen]
    return float(sim[order[0]]), float(np.abs(delta).mean()), float((delta > 10).mean())


def kbf_magnitude_effect(R, ids_by_group: dict, top_n: int = 5, mode: str = "centered") -> pd.DataFrame:
    """Bandingkan efek pembatasan magnitudo (selisih overall) pada tiga skenario rekomendasi:
      (A) Kosinus saja pada seluruh kelompok posisi (tanpa klaster, tanpa KBF);
      (B) Kosinus pada kolam klaster yang sama tanpa KBF;
      (C) Alur penuh: klaster + KBF dengan kriteria bawaan.
    """
    scenarios = ("A: Kosinus saja (semua)", "B: Klaster tanpa KBF", "C: Klaster + KBF (bawaan)")
    rows = []
    for g, ids in ids_by_group.items():
        G, S = R.groups[g], R.spaces[g][mode]
        idx_map = {int(p): i for i, p in enumerate(G["player_id"])}
        acc = {sc: {"top1": [], "diff": [], "weak": [], "empty": 0} for sc in scenarios}

        for pid in ids:
            i = idx_map[int(pid)]
            all_mask = np.ones(len(G), dtype=bool)
            all_mask[i] = False
            cl_mask = (G["cluster"] == G["cluster"].iloc[i]).to_numpy().copy()
            cl_mask[i] = False

            for sc, mask in ((scenarios[0], all_mask), (scenarios[1], cl_mask)):
                res = _eval_cosine_pool(G, S, i, mask, top_n)
                if res is None:
                    acc[sc]["empty"] += 1
                else:
                    acc[sc]["top1"].append(res[0])
                    acc[sc]["diff"].append(res[1])
                    acc[sc]["weak"].append(res[2])

            rec = R.recommend(int(pid), top_n=top_n, sim_mode=mode)
            if rec.candidates.empty:
                acc[scenarios[2]]["empty"] += 1
            else:
                delta = rec.target["overall"] - rec.candidates["overall"]
                acc[scenarios[2]]["top1"].append(float(rec.candidates["similarity"].iloc[0]))
                acc[scenarios[2]]["diff"].append(float(delta.abs().mean()))
                acc[scenarios[2]]["weak"].append(float((delta > 10).mean()))

        for sc in scenarios:
            d = acc[sc]
            rows.append({
                "kelompok": g,
                "skenario": sc,
                "skor_kosinus_top1": float(np.mean(d["top1"])) if d["top1"] else float("nan"),
                "selisih_overall_rata2": float(np.mean(d["diff"])) if d["diff"] else float("nan"),
                "kandidat_lebih_lemah_>10": float(np.mean(d["weak"])) if d["weak"] else float("nan"),
                "kueri_tanpa_hasil": int(d["empty"]),
            })
    return pd.DataFrame(rows)
