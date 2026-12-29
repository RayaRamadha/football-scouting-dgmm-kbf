"""Klasterisasi DGMM per kelompok posisi, penamaan klaster, dan cache (Subbab 3.7)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src import preprocessing as pp
from src.cluster_selection import apply_merge, merge_small_clusters, min_cluster_size, select_model
from src.split import split_group
from src.features import GK_ATTRS, NON_GK_ATTRS


def features_for(group: str) -> list[str]:
    """GK memakai 6 atribut goalkeeping; pemain lapangan memakai 29 atribut."""
    return GK_ATTRS if group == "GK" else NON_GK_ATTRS


def dims_for(group: str) -> tuple[int, int]:
    return (config.GK_R1, config.GK_R2) if group == "GK" else (config.R1, config.R2)


def standardize(X: np.ndarray):
    """Standardisasi per kolom dalam satu kelompok posisi (rata-rata 0, simpangan baku 1)."""
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd, mu, sd


def remove_level(Z: np.ndarray):
    """Buang komponen 'level kemampuan' tiap pemain.

    Z-score atribut mentah didominasi satu faktor umum (pemain bagus hampir di semua atribut),
    sehingga klaster cenderung memisahkan pemain berdasarkan tingkat kemampuan, bukan gaya.
    Dengan mengurangkan rata-rata Z-score tiap pemain (ipsatisasi), yang tersisa adalah profil
    RELATIF: atribut mana yang menonjol dibanding rata-rata pemain itu sendiri.

    Hasilnya terletak pada hiperbidang berdimensi p-1 (jumlah tiap baris = 0). Agar matriks
    kovarians model tidak singular, data diproyeksikan ke basis ortonormal berdimensi p-1
    (isometri: jarak dan Silhouette tidak berubah).

    Return: (Z_relatif [p dim, untuk penamaan/profil], Y_model [p-1 dim, masukan DGMM])
    """
    p = Z.shape[1]
    Zr = Z - Z.mean(1, keepdims=True)
    Q, _ = np.linalg.qr(np.column_stack([np.ones(p), np.eye(p)[:, : p - 1]]))
    B = Q[:, 1:]                                   # basis ortonormal komplemen vektor-1
    return Zr, Zr @ B


def pretty_attr(attr: str) -> str:
    """'movement_sprint_speed' -> 'Sprint Speed'."""
    return " ".join(attr.split("_")[1:]).title()


def name_clusters(Z: np.ndarray, labels: np.ndarray, attrs: list[str], n_cand: int = 5) -> dict:
    """Nama klaster dari dua atribut paling menonjol (rata-rata klaster tertinggi pada Z).

    Agar nama unik, pasangan atribut dicoba berurutan dari kandidat teratas:
    (1,2), (1,3), (2,3), (1,4), (2,4), (3,4), ... ; pasangan yang sama dalam urutan terbalik
    dianggap kembar. Jika semua terpakai, ditambah nomor. Klaster diproses dari yang terbesar.
    """
    order = np.argsort(-np.bincount(labels))
    names, used_pairs, used_names = {}, set(), set()
    pairs = [(i, j) for j in range(1, n_cand) for i in range(j)]
    for c in order:
        top = np.argsort(Z[labels == c].mean(0))[::-1][:n_cand]
        chosen = None
        for i, j in pairs:
            key = frozenset((top[i], top[j]))
            if key not in used_pairs:
                used_pairs.add(key)
                chosen = f"{pretty_attr(attrs[top[i]])} + {pretty_attr(attrs[top[j]])}"
                break
        if chosen is None:
            base = f"{pretty_attr(attrs[top[0]])} + {pretty_attr(attrs[top[1]])}"
            k = 2
            while f"{base} ({k})" in used_names:
                k += 1
            chosen = f"{base} ({k})"
        used_names.add(chosen)
        names[int(c)] = chosen
    return {c: names[c] for c in sorted(names)}


def group_matrix(df: pd.DataFrame, group: str, level_adjust: bool = config.LEVEL_ADJUST):
    """Matriks fitur satu kelompok posisi. Return (g, attrs, mu, sd, Zrel, Y).

    Y = masukan DGMM; Zrel = Z-score (relatif bila level_adjust) dalam ruang atribut untuk penamaan.
    """
    g = df[df["position_group"] == group].reset_index(drop=True)
    attrs = features_for(group)
    Z, mu, sd = standardize(g[attrs].to_numpy(float))
    Zrel, Y = remove_level(Z) if level_adjust else (Z, Z)
    return g, attrs, mu, sd, Zrel, Y


def split_matrix(df: pd.DataFrame, group: str, level_adjust: bool = config.LEVEL_ADJUST,
                 test_size: float = config.TEST_SIZE, seed: int = config.SPLIT_SEED):
    """Matriks fitur satu kelompok posisi dengan pembagian latih/uji.

    Standardisasi memakai rata-rata dan simpangan baku DATA LATIH SAJA (tanpa kebocoran), lalu
    diterapkan ke seluruh pemain. Ipsatisasi bersifat per pemain sehingga tidak membocorkan apa pun.

    Return dict: g, attrs, mu, sd, Z (relatif, seluruh pemain), Y (masukan DGMM, seluruh pemain),
    idx_tr, idx_te.
    """
    g = df[df["position_group"] == group].reset_index(drop=True)
    attrs = features_for(group)
    X = g[attrs].to_numpy(float)
    idx_tr, idx_te = split_group(g, test_size, seed)
    _, mu, sd = standardize(X[idx_tr])
    Z = (X - mu) / sd
    Zrel, Y = remove_level(Z) if level_adjust else (Z, Z)
    return {"g": g, "attrs": attrs, "mu": mu, "sd": sd, "Z": Zrel, "Y": Y,
            "idx_tr": idx_tr, "idx_te": idx_te}


def train_group(df: pd.DataFrame, group: str, verbose: bool = True,
                level_adjust: bool = config.LEVEL_ADJUST, test_size: float = config.TEST_SIZE,
                **kw) -> dict:
    """Latih DGMM satu kelompok posisi pada 80% pemain (latih); 20% (uji) hanya diberi klaster.

    Pemilihan (k1, k2), penggabungan klaster kecil, dan penamaan klaster memakai data latih saja.
    Pemain uji mendapat klaster lewat `predict_proba` model terlatih dan rencana penggabungan
    yang sama, sehingga semua pemain tetap punya klaster untuk sistem rekomendasi.
    """
    sm = split_matrix(df, group, level_adjust, test_size)
    g, attrs, Z, Y = sm["g"], sm["attrs"], sm["Z"], sm["Y"]
    tr, te = sm["idx_tr"], sm["idx_te"]
    r1, r2 = dims_for(group)
    min_size = min_cluster_size(len(tr))
    if verbose:
        print(f"[{group}] N={len(g):,} (latih {len(tr):,} / uji {len(te):,})  p={Y.shape[1]}  "
              f"r1={r1}  r2={r2}  level_adjust={level_adjust}  min_klaster={min_size}")
    model, table, models = select_model(
        Y[tr], ref_labels=g["primary_position"].to_numpy()[tr], r1=r1, r2=r2,
        min_size=min_size, verbose=verbose, **kw)
    lab_tr, proba_tr, _, removed = merge_small_clusters(
        model.predict_proba(Y[tr]), min_size, return_removed=True)
    lab_te, proba_te = apply_merge(model.predict_proba(Y[te]), removed)

    n_k = proba_tr.shape[1]
    labels = np.empty(len(g), int)
    proba = np.zeros((len(g), n_k))
    labels[tr], proba[tr] = lab_tr, proba_tr
    labels[te], proba[te] = lab_te, proba_te
    split = np.full(len(g), "train", dtype=object)
    split[te] = "test"

    names = name_clusters(Z[tr], lab_tr, attrs)
    table.insert(0, "kelompok", group)
    return {"group": group, "players": g, "attrs": attrs, "mu": sm["mu"], "sd": sm["sd"],
            "Z": Z, "Y": Y, "idx_tr": tr, "idx_te": te, "split": split, "min_size": min_size,
            "removed": removed, "model": model, "table": table, "models": models,
            "labels": labels, "proba": proba, "names": names, "level_adjust": level_adjust}


def to_frame(res: dict) -> pd.DataFrame:
    g = res["players"]
    lab = res["labels"]
    return pd.DataFrame({
        "player_id": g["player_id"].to_numpy(),
        "position_group": res["group"],
        "split": res["split"],
        "cluster": lab,
        "cluster_id": [f"{res['group']}-{c}" for c in lab],
        "cluster_name": [res["names"][int(c)] for c in lab],
        "cluster_prob": res["proba"].max(1),
    })


def train_all(df: pd.DataFrame | None = None, save: bool = True, verbose: bool = True,
              level_adjust: bool = config.LEVEL_ADJUST, test_size: float = config.TEST_SIZE):
    """Latih DGMM untuk keempat kelompok posisi, simpan ke cache/, return (frame, hasil, tabel)."""
    if df is None:
        df = pp.load_clean()
    results = {g: train_group(df, g, verbose=verbose, level_adjust=level_adjust, test_size=test_size)
               for g in config.POSITION_ORDER}
    clusters = pd.concat([to_frame(r) for r in results.values()], ignore_index=True)
    tables = pd.concat([r["table"] for r in results.values()], ignore_index=True)
    if save:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
        clusters.to_pickle(config.CLUSTERS_PATH)
        tables.to_csv(config.TABLES_DIR / "dgmm_selection.csv", index=False)
        for g, r in results.items():
            with open(config.MODELS_DIR / f"{g}.pkl", "wb") as f:
                pickle.dump({"model": r["model"], "attrs": r["attrs"], "mu": r["mu"],
                             "sd": r["sd"], "names": r["names"], "removed": r["removed"],
                             "min_size": r["min_size"], "level_adjust": r["level_adjust"],
                             "test_size": test_size}, f)
    return clusters, results, tables


def load_clusters() -> pd.DataFrame:
    return pd.read_pickle(config.CLUSTERS_PATH)


def level_dependence(clusters: pd.DataFrame, df: pd.DataFrame) -> pd.Series:
    """Eta^2 overall rating terhadap klaster per posisi (0 = klaster tidak terkait level, 1 = identik)."""
    m = clusters.merge(df[["player_id", "overall"]], on="player_id")
    out = {}
    for g, s in m.groupby("position_group"):
        grand = s["overall"].mean()
        ss_b = sum(len(x) * (x["overall"].mean() - grand) ** 2 for _, x in s.groupby("cluster"))
        out[g] = ss_b / ((s["overall"] - grand) ** 2).sum()
    return pd.Series(out).reindex(config.POSITION_ORDER)


if __name__ == "__main__":
    c, _, t = train_all()
    print(c.groupby(["position_group", "cluster_name"]).size())
