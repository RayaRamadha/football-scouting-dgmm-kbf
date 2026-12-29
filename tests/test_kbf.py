import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kbf import position_mask, run_kbf


def _pool():
    return pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5],
        "player_positions": ["ST, CF", "LCB", "CB, RB", "CM, CB", "ST"],
        "age": [20, 25, 22, 30, 24],
        "value_eur": [1_000_000, 2_000_000, 3_000_000, 4_000_000, 10_000_000],
    })


def test_position_exact_token_not_substring():
    m = position_mask(_pool()["player_positions"], "CB")
    assert m.tolist() == [False, False, True, True, False]      # 'LCB' tidak ikut


def test_hard_constraints_no_relaxation():
    r = run_kbf(_pool(), "ST", max_age=25, max_value=5_000_000)
    assert r.status == "ok" and r.candidates["player_id"].tolist() == [1]
    assert len(r.relax_log) == 1


def test_value_relaxation_compounds_10pct():
    # ST dengan nilai 10 jt, batas awal 7 jt: butuh 1,1^4 x 7 = 10,25 jt (ronde 4)
    r = run_kbf(_pool()[_pool().player_id == 5], "ST", max_age=30, max_value=7_000_000)
    assert r.status == "relaxed"
    assert r.relax_log[-1]["tahap"] == "relaksasi nilai pasar" and r.relax_log[-1]["ronde"] == 4
    assert abs(r.max_value_used - 7_000_000 * 1.1 ** 4) < 1e-6


def test_age_relaxation_after_value_exhausted():
    # CM berusia 30 dengan batas usia 27: nilai tidak membantu, usia perlu +3
    r = run_kbf(_pool()[_pool().player_id == 4], "CM", max_age=27, max_value=10_000_000)
    assert r.status == "relaxed"
    assert r.relax_log[-1]["tahap"] == "relaksasi usia" and r.relax_log[-1]["ronde"] == 3


def test_value_relax_max_is_61pct():
    r = run_kbf(_pool()[_pool().player_id == 5], "ST", max_age=10, max_value=1.0,
                value_rounds=5, age_rounds=0)
    assert r.status == "failed"
    assert abs(r.max_value_used - 1.1 ** 5) < 1e-9


def test_position_never_relaxed():
    r = run_kbf(_pool(), "GK", max_age=99, max_value=1e12)
    assert r.status == "failed" and r.n_position == 0
