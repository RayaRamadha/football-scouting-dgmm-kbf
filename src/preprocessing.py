"""Pra-pemrosesan data FC26 (Subbab 3.5 proposal), versi revisi.

Urutan tahapan:
  1. Muat CSV
  2. Validasi/hapus duplikat berdasarkan player_id
  3. Tangani value_eur tidak tersedia (<= 0 atau NaN):
       - ZERO_VALUE_POLICY = "impute": pertahankan, estimasi nilai (regresi log-linear), beri flag
       - ZERO_VALUE_POLICY = "drop"   : buang
  4. Tentukan kelompok posisi dari posisi utama; catat pemain lintas-kelompok; buang yang tidak dikenali
  5. Imputasi goalkeeping_speed untuk non-GK (proxy dari 5 atribut GK lain pada non-GK)
  6. club_name / league_name kosong -> 'Free Agent' / 'Tanpa Liga' (+ flag is_free_agent)
  7. Validasi: tidak ada NaN pada atribut teknis (imputasi median hanya bila ada)
  8. Z-score PER KELOMPOK POSISI (simpangan baku populasi), hanya atas atribut yang relevan
     untuk kelompok itu (GK: 6 atribut GK; lainnya: 29 atribut lapangan)
  9. Simpan DataFrame bersih
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.features import GK_ATTRS, ID_COLS, NON_GK_ATTRS, TECH_ATTRS, Z_PREFIX

_CODE_TO_GROUP = {code: g for g, codes in config.POSITION_GROUPS.items() for code in codes}


# ------------------------------------------------------------------ langkah individual
def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8-sig") as f:
        sep = ";" if ";" in f.readline() else ","
    return pd.read_csv(path, sep=sep, low_memory=False)


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop_duplicates(subset="player_id", keep="first").copy()


# ---- nilai pasar
def flag_value_missing(df: pd.DataFrame, min_value=config.MIN_VALUE_EUR) -> pd.DataFrame:
    """Tandai pemain tanpa nilai pasar (NaN atau <= min_value)."""
    df = df.copy()
    df["value_imputed"] = df["value_eur"].fillna(0) <= min_value
    return df


def _value_design(d: pd.DataFrame) -> np.ndarray:
    o, p, a = d["overall"].to_numpy(float), d["potential"].to_numpy(float), d["age"].to_numpy(float)
    return np.column_stack([np.ones(len(d)), o, o ** 2, p, a, a ** 2])


def fit_value_model(df: pd.DataFrame) -> dict:
    """Regresi log(value_eur) ~ overall + overall^2 + potential + age + age^2 pada pemain bernilai > 0."""
    ok = df[~df["value_imputed"]]
    y = np.log(ok["value_eur"].to_numpy(float))
    X = _value_design(ok)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"beta": beta, "r2": float(r2), "mae_log": float(np.abs(res).mean()), "n_fit": int(len(ok))}


def impute_value(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Isi value_eur untuk baris ber-flag value_imputed. Return (df, info model)."""
    df = df.copy()
    info = fit_value_model(df)
    m = df["value_imputed"]
    est = np.exp(_value_design(df[m]) @ info["beta"])
    df["value_eur"] = df["value_eur"].astype(float)
    df.loc[m, "value_eur"] = np.clip(np.round(est, -3), 1000, None)
    info["n_imputed"] = int(m.sum())
    return df, info


def filter_value(df: pd.DataFrame, min_value=config.MIN_VALUE_EUR) -> pd.DataFrame:
    """Perilaku lama (policy 'drop'): buang pemain tanpa nilai pasar."""
    return df[df["value_eur"].fillna(0) > min_value].copy()


# ---- posisi
def primary_position(positions: pd.Series) -> pd.Series:
    """Kode pertama pada kolom player_positions, mis. 'CM, CDM, RB' -> 'CM'."""
    return positions.astype("string").str.split(",").str[0].str.strip()


def _groups_of(positions: str) -> list[str]:
    return [_CODE_TO_GROUP.get(c.strip(), "Other") for c in str(positions).split(",")]


def add_position_group(df: pd.DataFrame) -> pd.DataFrame:
    """primary_position, position_group, serta info lintas-kelompok:
    n_groups_spanned (jumlah kelompok berbeda di seluruh posisi pemain) dan
    secondary_groups (kelompok lain selain kelompok utama, dipisah '|')."""
    df = df.copy()
    df["primary_position"] = primary_position(df["player_positions"])
    df["position_group"] = df["primary_position"].map(_CODE_TO_GROUP).fillna("Other")
    all_groups = df["player_positions"].apply(_groups_of)
    df["n_groups_spanned"] = all_groups.apply(lambda l: len(set(l) - {"Other"}))
    df["secondary_groups"] = [
        "|".join(sorted(set(l) - {"Other", g})) for l, g in zip(all_groups, df["position_group"])
    ]
    return df


def filter_position(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["position_group"] != "Other"].copy()


# ---- atribut
def impute_goalkeeping_speed(df: pd.DataFrame) -> pd.DataFrame:
    """GK: median GK. Non-GK: kolom ini kosong 100% pada data mentah; diisi proxy berupa median
    dari 5 atribut GK lain pada non-GK (bernilai ~10 di FC26), bukan 0, agar konsisten.
    Atribut ini tidak dipakai model untuk non-GK."""
    df = df.copy()
    is_gk = df["position_group"] == "GK"
    gk_median = df.loc[is_gk, "goalkeeping_speed"].median()
    df.loc[is_gk, "goalkeeping_speed"] = df.loc[is_gk, "goalkeeping_speed"].fillna(gk_median)
    other_gk = [a for a in GK_ATTRS if a != "goalkeeping_speed"]
    proxy = float(np.nanmedian(df.loc[~is_gk, other_gk].to_numpy(float))) if (~is_gk).any() else 0.0
    df.loc[~is_gk, "goalkeeping_speed"] = df.loc[~is_gk, "goalkeeping_speed"].fillna(proxy)
    return df


def fill_club_name(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_free_agent"] = df["club_name"].isna()
    df["club_name"] = df["club_name"].fillna(config.FREE_AGENT_LABEL)
    df["league_name"] = df["league_name"].fillna(config.NO_LEAGUE_LABEL)
    return df


def impute_other_attrs(df: pd.DataFrame) -> pd.DataFrame:
    """Median kolom untuk nilai kosong tersisa pada atribut teknis (pengaman; pada FC26 tidak terpakai)."""
    df = df.copy()
    for col in TECH_ATTRS:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def attrs_for(group: str) -> list[str]:
    return GK_ATTRS if group == "GK" else NON_GK_ATTRS


def add_zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score per kelompok posisi (ddof=0) atas atribut yang relevan untuk kelompok itu.

    Kolom z_* untuk atribut yang tidak relevan (mis. z_goalkeeping_* pada non-GK) bernilai NaN.
    Kolom mentah tetap dipertahankan untuk tampilan.
    """
    df = df.copy()
    z = pd.DataFrame(np.nan, index=df.index, columns=[Z_PREFIX + c for c in TECH_ATTRS])
    for g in df["position_group"].unique():
        idx = df.index[df["position_group"] == g]
        cols = attrs_for(g)
        sub = df.loc[idx, cols]
        sd = sub.std(ddof=0).replace(0, 1.0)
        z.loc[idx, [Z_PREFIX + c for c in cols]] = ((sub - sub.mean()) / sd).to_numpy()
    return pd.concat([df, z], axis=1)


# ------------------------------------------------------------------ pipeline
def run_pipeline(path=config.RAW_PATH, verbose=True, policy: str | None = None):
    """Jalankan seluruh pra-pemrosesan. Return (df_bersih, laporan)."""
    policy = policy or config.ZERO_VALUE_POLICY
    assert policy in ("impute", "drop"), policy
    log = []

    def step(name, before, after, note=""):
        log.append({"tahap": name, "baris_sebelum": before, "baris_sesudah": after,
                    "dibuang": before - after, "catatan": note})
        if verbose:
            print(f"{name:<34} {before:>7,} -> {after:>7,}  (-{before - after:,})  {note}")

    raw = load_raw(path)
    n_raw = len(raw)
    missing_before = raw[TECH_ATTRS].isna().mean().mul(100)

    df = drop_duplicates(raw)
    step("Hapus duplikat (player_id)", n_raw, len(df))

    df = flag_value_missing(df)
    n = len(df)
    n_flag = int(df["value_imputed"].sum())
    value_info = None
    if policy == "impute":
        df, value_info = impute_value(df)
        step("Nilai pasar tidak tersedia", n, len(df), f"diimputasi: {n_flag}")
    else:
        df = filter_value(df)
        step("Nilai pasar tidak tersedia", n, len(df), "dibuang")

    n = len(df)
    df = add_position_group(df)
    df = filter_position(df)
    step("Filter posisi dikenali", n, len(df))

    df = impute_goalkeeping_speed(df)
    df = fill_club_name(df)
    df = impute_other_attrs(df)
    df = add_zscore(df)

    extra = ["primary_position", "position_group", "n_groups_spanned", "secondary_groups",
             "is_free_agent", "value_imputed"]
    keep = ID_COLS + extra + TECH_ATTRS + [Z_PREFIX + a for a in TECH_ATTRS]
    df = df[keep].reset_index(drop=True)

    report = {
        "n_raw": n_raw,
        "n_clean": len(df),
        "policy": policy,
        "value_model": value_info,
        "log": pd.DataFrame(log),
        "group_counts": df["position_group"].value_counts().reindex(config.POSITION_ORDER),
        "missing_before": missing_before[missing_before > 0],
        "missing_after": df[TECH_ATTRS].isna().mean().mul(100).loc[lambda s: s > 0],
    }
    return df, report


def save_clean(df: pd.DataFrame, path=config.CLEAN_PATH) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(path)


def load_clean(path=config.CLEAN_PATH) -> pd.DataFrame:
    return pd.read_pickle(path)


if __name__ == "__main__":
    data, rep = run_pipeline()
    save_clean(data)
    print("\nJumlah per kelompok posisi:\n", rep["group_counts"])
    print(f"Disimpan: {config.CLEAN_PATH}")
