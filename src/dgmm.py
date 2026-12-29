"""Deep Gaussian Mixture Model (DGMM) dua lapisan dengan estimasi Stochastic EM.

Mengikuti Viroli & McLachlan (2019) dan Subbab 3.7 proposal:

    y   = eta1[s1] + Lam1[s1] z1 + u1,   u1 ~ N(0, Psi1[s1])   (Psi diagonal)
    z1  = eta2[s2] + Lam2[s2] z2 + u2,   u2 ~ N(0, Psi2[s2]),  z2 ~ N(0, I)

Jalur s = (s1, s2) memiliki bobot pi[s1, s2]; jumlah komponen total k = k1 * k2.
Secara marginal, y | s ~ N(mu_s, Sigma_s) dengan
    mu_s    = eta1[s1] + Lam1[s1] eta2[s2]
    Sigma_s = Psi1[s1] + Lam1[s1] (Psi2[s2] + Lam2[s2] Lam2[s2]^T) Lam1[s1]^T
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

LOG2PI = np.log(2 * np.pi)


class DGMM:
    def __init__(self, k1=3, k2=2, r1=10, r2=5, M=5, max_iter=100, tol=1e-4,
                 patience=3, psi_min=(1e-3, 1e-2), init_sigma=0.4, seed=42,
                 verbose=False):
        if not 1 <= r2 < r1:
            raise ValueError("Diperlukan 1 <= r2 < r1.")
        self.k1, self.k2, self.r1, self.r2 = k1, k2, r1, r2
        self.M, self.max_iter, self.tol, self.patience = M, max_iter, tol, patience
        self.psi_min = psi_min
        self.init_sigma = init_sigma
        self.seed = seed
        self.verbose = verbose
        self.ll_trace_: list[float] = []

    # ------------------------------------------------------------------ utilitas
    @property
    def K(self):
        return self.k1 * self.k2

    def n_params(self, p=None):
        """Jumlah parameter bebas (Persamaan 3.5 proposal)."""
        p = self.p_ if p is None else p
        k1, k2, r1, r2 = self.k1, self.k2, self.r1, self.r2
        return k1 * (p * r1 + 2 * p) + k2 * (r1 * r2 + 2 * r1) + (k1 * k2 - 1)

    def bic(self, Y):
        """BIC = -2 loglik + d ln N (lebih rendah lebih baik)."""
        return -2.0 * self.loglik(Y) + self.n_params(Y.shape[1]) * np.log(len(Y))

    def _params(self):
        return {k: getattr(self, k).copy() for k in
                ("eta1", "Lam1", "psi1", "eta2", "Lam2", "psi2", "pi")}

    def _set(self, prm):
        for k, v in prm.items():
            setattr(self, k, v.copy())

    # ------------------------------------------------------------------ inisialisasi
    def _init(self, Y, rng):
        n, p = Y.shape
        k1, k2, r1, r2 = self.k1, self.k2, self.r1, self.r2
        if r1 >= p:
            raise ValueError(f"r1={r1} harus < dimensi data p={p}.")
        km = KMeans(n_clusters=k1, n_init=10, random_state=self.seed).fit(Y)
        self.eta1 = np.zeros((k1, p))
        self.Lam1 = np.zeros((k1, p, r1))
        self.psi1 = np.zeros((k1, p))
        frac = np.zeros(k1)
        for j in range(k1):
            Yj = Y[km.labels_ == j]
            frac[j] = len(Yj) / n
            mu = Yj.mean(0)
            Yc = Yj - mu
            _, S, Vt = np.linalg.svd(Yc, full_matrices=False)
            r = min(r1, len(S))
            lam = (S[:r] ** 2) / max(len(Yj) - 1, 1)
            V = Vt[:r].T
            L = np.zeros((p, r1))
            L[:, :r] = V * np.sqrt(lam)        # z1 ~ N(0, I) -> beban = V sqrt(lambda)
            resid = Yc - Yc @ V @ V.T
            self.eta1[j], self.Lam1[j] = mu, L
            self.psi1[j] = np.maximum(resid.var(0), self.psi_min[0])
        self.eta2 = rng.normal(0, self.init_sigma, (k2, r1))
        self.Lam2 = rng.normal(0, self.init_sigma, (k2, r1, r2))
        self.psi2 = np.full((k2, r1), 0.2)
        self.pi = np.repeat(frac[:, None] / k2, k2, axis=1)

    # ------------------------------------------------------------------ densitas marginal
    def _joint_logw(self, Y):
        """log(pi_s) + log N(y; mu_s, Sigma_s) untuk setiap jalur s -> (n, K)."""
        n, p = Y.shape
        out = np.empty((n, self.K))
        for s1 in range(self.k1):
            L1 = self.Lam1[s1]
            for s2 in range(self.k2):
                k = s1 * self.k2 + s2
                mu = self.eta1[s1] + L1 @ self.eta2[s2]
                Sz = np.diag(self.psi2[s2]) + self.Lam2[s2] @ self.Lam2[s2].T
                Sigma = np.diag(self.psi1[s1]) + L1 @ Sz @ L1.T
                C = np.linalg.cholesky(Sigma)
                sol = solve_triangular(C, (Y - mu).T, lower=True)
                logdet = 2.0 * np.log(np.diag(C)).sum()
                out[:, k] = (np.log(max(self.pi[s1, s2], 1e-300))
                             - 0.5 * (p * LOG2PI + logdet + (sol ** 2).sum(0)))
        return out

    def loglik(self, Y):
        return float(logsumexp(self._joint_logw(Y), axis=1).sum())

    def predict_proba_path(self, Y):
        lw = self._joint_logw(Y)
        return np.exp(lw - logsumexp(lw, axis=1, keepdims=True))

    # ------------------------------------------------------------------ S, E, M
    def _s_step(self, post, rng):
        u = rng.random((len(post), 1))
        return np.minimum((u > post.cumsum(1)).sum(1), self.K - 1)

    def _e_step(self, Y, s, rng):
        n, M, r1, r2 = len(Y), self.M, self.r1, self.r2
        Z1 = np.zeros((n, M, r1))
        Z2 = np.zeros((n, M, r2))
        for k in range(self.K):
            idx = np.where(s == k)[0]
            if len(idx) == 0:
                continue
            s1, s2 = divmod(k, self.k2)
            L1, ps1 = self.Lam1[s1], self.psi1[s1]
            Sz = np.diag(self.psi2[s2]) + self.Lam2[s2] @ self.Lam2[s2].T
            Szi = np.linalg.inv(Sz)
            A = L1.T / ps1                                   # Lam' Psi^-1  (r1 x p)
            V = np.linalg.inv(Szi + A @ L1)
            V = (V + V.T) / 2
            m = ((A @ (Y[idx] - self.eta1[s1]).T).T + Szi @ self.eta2[s2]) @ V
            Cv = np.linalg.cholesky(V)
            z1 = m[:, None, :] + rng.standard_normal((len(idx), M, r1)) @ Cv.T
            # z2 | z1
            B = self.Lam2[s2].T / self.psi2[s2]              # (r2 x r1)
            V2 = np.linalg.inv(np.eye(r2) + B @ self.Lam2[s2])
            V2 = (V2 + V2.T) / 2
            m2 = ((z1 - self.eta2[s2]) @ B.T) @ V2
            Cv2 = np.linalg.cholesky(V2)
            z2 = m2 + rng.standard_normal((len(idx), M, r2)) @ Cv2.T
            Z1[idx], Z2[idx] = z1, z2
        return Z1, Z2

    @staticmethod
    def _ols(X, T, psi_min):
        """Regresi T ~ [1, X]; return (intercept, beban, psi diagonal)."""
        D = np.hstack([np.ones((len(X), 1)), X])
        G = D.T @ D + 1e-6 * len(D) * np.eye(D.shape[1])
        B = np.linalg.solve(G, D.T @ T)
        res = T - D @ B
        return B[0], B[1:].T, np.maximum((res ** 2).mean(0), psi_min)

    def _m_step(self, Y, s, Z1, Z2):
        n, M = len(Y), self.M
        s1_of, s2_of = s // self.k2, s % self.k2
        min_obs = 2 * (self.r1 + 1)
        for j in range(self.k1):
            idx = np.where(s1_of == j)[0]
            if len(idx) * M < min_obs * 2:
                continue                                      # komponen kosong: parameter lama
            X = Z1[idx].reshape(-1, self.r1)
            T = np.repeat(Y[idx], M, axis=0)
            self.eta1[j], self.Lam1[j], self.psi1[j] = self._ols(X, T, self.psi_min[0])
        for j in range(self.k2):
            idx = np.where(s2_of == j)[0]
            if len(idx) * M < min_obs * 2:
                continue
            X = Z2[idx].reshape(-1, self.r2)
            T = Z1[idx].reshape(-1, self.r1)
            self.eta2[j], self.Lam2[j], self.psi2[j] = self._ols(X, T, self.psi_min[1])
        cnt = np.bincount(s, minlength=self.K).reshape(self.k1, self.k2).astype(float)
        cnt = np.maximum(cnt, 1e-6)
        self.pi = cnt / cnt.sum()

    # ------------------------------------------------------------------ fit / predict
    def fit(self, Y):
        Y = np.asarray(Y, dtype=float)
        rng = np.random.default_rng(self.seed)
        self.p_ = Y.shape[1]
        self._init(Y, rng)

        best_ll, best = -np.inf, None
        prev, stable = None, 0
        converged = False
        self.ll_trace_ = []
        for it in range(self.max_iter):
            lw = self._joint_logw(Y)
            lse = logsumexp(lw, axis=1, keepdims=True)
            ll = float(lse.sum())
            self.ll_trace_.append(ll)
            if ll > best_ll:
                best_ll, best = ll, self._params()
            if prev is not None:
                stable = stable + 1 if abs(ll - prev) / abs(prev) < self.tol else 0
                if stable >= self.patience:
                    converged = True
                    break
            prev = ll
            s = self._s_step(np.exp(lw - lse), rng)
            Z1, Z2 = self._e_step(Y, s, rng)
            self._m_step(Y, s, Z1, Z2)
            if self.verbose and it % 10 == 0:
                print(f"  iter {it:3d}  loglik {ll:,.1f}")

        ll_end = self.loglik(Y)                               # parameter setelah update terakhir
        self.ll_trace_.append(ll_end)
        if ll_end > best_ll:
            best_ll, best = ll_end, self._params()
        self._set(best)                                       # simpan log-likelihood terbaik
        self.converged_ = converged
        self.loglik_ = best_ll
        self.n_iter_ = len(self.ll_trace_)

        # label MAP, jalur dinomori ulang berurutan
        path = self.predict_proba_path(Y).argmax(1)
        self.used_paths_ = np.unique(path)
        self._remap = {int(p): i for i, p in enumerate(self.used_paths_)}
        return self

    def predict_proba(self, Y):
        """Peluang posterior per klaster (jalur terpakai) -> (n, n_clusters)."""
        P = self.predict_proba_path(np.asarray(Y, dtype=float))
        return P[:, self.used_paths_]

    def predict(self, Y):
        path = self.predict_proba_path(np.asarray(Y, dtype=float)).argmax(1)
        return np.array([self._remap.get(int(p), -1) for p in path])

    @property
    def n_clusters_(self):
        return len(self.used_paths_)


def make_dgmm(k1: int, k2: int = config.K2, r1: int = config.R1, r2: int = config.R2,
              seed: int = config.SEED, **kw) -> DGMM:
    """Buat instance DGMM dengan parameter iterasi/toleransi/SEM dari config.py."""
    params = {
        "M": config.SEM_SAMPLES,
        "max_iter": config.MAX_ITER,
        "tol": config.TOL,
    }
    params.update(kw)
    return DGMM(k1=k1, k2=k2, r1=r1, r2=r2, seed=seed, **params)
