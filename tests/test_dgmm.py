import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.dgmm import DGMM, make_dgmm


def _blobs(n=240, p=8, seed=0):
    """Dua gerombol terpisah jelas di p dimensi."""
    rng = np.random.default_rng(seed)
    a = rng.normal(-3.0, 0.6, (n // 2, p))
    b = rng.normal(+3.0, 0.6, (n // 2, p))
    return np.vstack([a, b]), np.r_[np.zeros(n // 2, int), np.ones(n // 2, int)]


def _fit(Y, seed=1, **kw):
    args = dict(k1=2, k2=1, r1=4, r2=2, M=3, max_iter=25, seed=seed)
    args.update(kw)
    return DGMM(**args).fit(Y)


def test_invalid_dims_rejected():
    with pytest.raises(ValueError):
        DGMM(r1=3, r2=3)
    with pytest.raises(ValueError):
        DGMM(r1=3, r2=0)


def test_r1_must_be_below_data_dim():
    Y, _ = _blobs(p=4)
    with pytest.raises(ValueError):
        DGMM(k1=2, k2=1, r1=4, r2=2).fit(Y)


def test_n_params_matches_formula():
    m = DGMM(k1=4, k2=2, r1=10, r2=5)
    p = 28
    expected = 4 * (p * 10 + 2 * p) + 2 * (10 * 5 + 2 * 10) + (4 * 2 - 1)
    assert m.n_params(p) == expected


def test_posterior_rows_sum_to_one():
    Y, _ = _blobs()
    m = _fit(Y)
    P = m.predict_proba(Y)
    assert P.shape == (len(Y), m.n_clusters_)
    assert np.all(P >= 0)
    # hanya jalur terpakai yang dikembalikan, jadi jumlah baris <= 1 dan mendekati 1
    assert np.all(P.sum(1) <= 1 + 1e-9)
    full = m.predict_proba_path(Y)
    assert np.allclose(full.sum(1), 1.0)


def test_recovers_two_obvious_clusters():
    Y, truth = _blobs()
    m = _fit(Y)
    lab = m.predict(Y)
    # kecocokan label (abaikan permutasi): salah satu dari dua pemetaan harus hampir sempurna
    acc = max((lab == truth).mean(), (lab == 1 - truth).mean())
    assert acc > 0.95


def test_labels_are_consecutive_from_zero():
    Y, _ = _blobs()
    m = _fit(Y)
    lab = m.predict(Y)
    assert set(np.unique(lab)) == set(range(m.n_clusters_))


def test_same_seed_is_reproducible():
    Y, _ = _blobs()
    a, b = _fit(Y, seed=7), _fit(Y, seed=7)
    assert np.array_equal(a.predict(Y), b.predict(Y))
    assert a.loglik_ == pytest.approx(b.loglik_)


def test_loglik_finite_and_bic_formula():
    Y, _ = _blobs()
    m = _fit(Y)
    ll = m.loglik(Y)
    assert np.isfinite(ll)
    assert m.bic(Y) == pytest.approx(-2 * ll + m.n_params(Y.shape[1]) * np.log(len(Y)))


def test_best_loglik_kept_not_last():
    """fit() menyimpan parameter dengan log-likelihood terbaik selama iterasi."""
    Y, _ = _blobs()
    m = _fit(Y)
    assert m.loglik_ >= max(m.ll_trace_) - 1e-6
    assert m.loglik(Y) == pytest.approx(m.loglik_)


def test_converged_flag_true_and_false():
    Y, _ = _blobs()
    m_conv = _fit(Y, max_iter=80, tol=1e-2)
    assert m_conv.converged_ is True
    m_limit = _fit(Y, max_iter=1, tol=1e-12)
    assert m_limit.converged_ is False
    assert m_limit.n_iter_ == 2


def test_make_dgmm_reads_config_and_allows_override():
    m = make_dgmm(k1=2, k2=1, r1=4, r2=2, seed=5)
    assert m.M == config.SEM_SAMPLES
    assert m.max_iter == config.MAX_ITER
    assert m.tol == config.TOL
    m_ov = make_dgmm(k1=2, k2=1, r1=4, r2=2, seed=5, max_iter=15)
    assert m_ov.max_iter == 15
