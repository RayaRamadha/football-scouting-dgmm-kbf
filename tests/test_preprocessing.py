import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import preprocessing as pp
from src.features import GK_ATTRS, NON_GK_ATTRS, TECH_ATTRS, Z_PREFIX


def _toy(n_extra=0):
    rng = np.random.RandomState(0)
    specs = [("ST, CF", 1e6, "A"), ("CM, CDM", 2e6, None), ("GK", 5e5, "B"),
             ("CB", 0, "C"), ("XX", 1e6, "D"), ("GK", 7e5, "E"),
             ("CB, LB, CM", 3e6, "F"), ("RW", 4e6, "G"), ("CAM, ST", 6e6, "H"), ("LB", 8e5, "I")]
    rows = []
    for i, (pos, val, club) in enumerate(specs):
        r = {"player_id": i, "player_positions": pos, "value_eur": val, "club_name": club,
             "league_name": None if club is None else "L", "overall": 60 + i, "potential": 65 + i,
             "age": 20 + i}
        r.update({a: float(50 + i + rng.randint(0, 5)) for a in TECH_ATTRS})
        r["goalkeeping_speed"] = np.nan if pos != "GK" else 40.0 + i
        rows.append(r)
    rows.append(dict(rows[0]))  # duplikat player_id=0
    return pd.DataFrame(rows)


def test_dedup():
    assert pp.drop_duplicates(_toy())["player_id"].is_unique


def test_value_flag_and_imputation():
    df = pp.flag_value_missing(pp.drop_duplicates(_toy()))
    assert df["value_imputed"].sum() == 1 and df.loc[3, "value_imputed"]
    out, info = pp.impute_value(df)
    assert (out["value_eur"] > 0).all()
    assert info["n_imputed"] == 1
    assert out.loc[~out["value_imputed"], "value_eur"].equals(df.loc[~df["value_imputed"], "value_eur"].astype(float))


def test_value_drop_policy():
    df = pp.filter_value(pp.drop_duplicates(_toy()))
    assert (df["value_eur"] > 0).all() and 3 not in df["player_id"].values


def test_primary_position_and_group():
    df = pp.add_position_group(_toy())
    assert df.loc[0, "primary_position"] == "ST"
    assert df.loc[0, "position_group"] == "Forward"
    assert df.loc[4, "position_group"] == "Other"
    assert "Other" not in pp.filter_position(df)["position_group"].values


def test_cross_group_info():
    df = pp.add_position_group(_toy())
    assert df.loc[0, "n_groups_spanned"] == 1                     # ST, CF(tak dikenal) -> 1 kelompok
    assert df.loc[1, "n_groups_spanned"] == 1                     # CM, CDM -> Midfielder saja
    assert df.loc[6, "n_groups_spanned"] == 2                     # CB, LB, CM
    assert df.loc[6, "position_group"] == "Defender" and df.loc[6, "secondary_groups"] == "Midfielder"
    assert df.loc[8, "secondary_groups"] == "Forward"             # CAM, ST


def test_gk_speed_imputation():
    df = pp.add_position_group(_toy())
    df.loc[2, "goalkeeping_speed"] = np.nan
    out = pp.impute_goalkeeping_speed(df)
    nongk = out["position_group"] != "GK"
    assert out.loc[nongk, "goalkeeping_speed"].notna().all()
    assert out.loc[nongk, "goalkeeping_speed"].nunique() == 1      # satu nilai proxy
    assert out.loc[2, "goalkeeping_speed"] == df.loc[df.position_group == "GK", "goalkeeping_speed"].median()


def test_free_agent_and_no_league():
    out = pp.fill_club_name(_toy())
    assert out.loc[1, "club_name"] == "Free Agent" and out.loc[1, "is_free_agent"]
    assert out.loc[1, "league_name"] == "Tanpa Liga" and not out.loc[0, "is_free_agent"]


def test_zscore_per_group():
    df = pp.add_position_group(_toy())
    df = pp.filter_position(df)
    df = pp.add_zscore(pp.impute_other_attrs(pp.impute_goalkeeping_speed(df)))
    fw = df[df.position_group == "Forward"]
    col = Z_PREFIX + "attacking_finishing"
    assert abs(fw[col].mean()) < 1e-9 and abs(fw[col].std(ddof=0) - 1) < 1e-9 or len(fw) < 2
    # atribut GK hanya bermakna untuk GK, atribut lapangan hanya untuk non-GK
    assert df.loc[df.position_group != "GK", Z_PREFIX + "goalkeeping_diving"].isna().all()
    assert df.loc[df.position_group == "GK", Z_PREFIX + NON_GK_ATTRS[0]].isna().all()
    gk = df[df.position_group == "GK"][Z_PREFIX + GK_ATTRS[0]]
    assert abs(gk.mean()) < 1e-9
