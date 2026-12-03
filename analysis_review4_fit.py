"""Post hoc check of the mechanism in Section 6.1: least-squares fits of each deterministic trajectory on the training
points of the EXT split within (a) trigonometric polynomials of period 2 in s and degree d, (b) linear functions of s,
(c) 15 tanh features a*tanh(w s + b) with w, b drawn as at initialization of D (averaged over 100 draws). Ridge penalty per compartment chosen on the validation window [0.7, 0.8). Reports the
NRMSE (per compartment, divided by the training range) on the training points and on the extrapolation window [0.8, 1].
Writes results_review4_fit.csv."""
import numpy as np
import pandas as pd
import experiment as E
import hqnn

Y = E.deterministic(); s = E.TGRID / E.T
tr, va, te = E.split('EXT')
mn, rg = Y[tr].min(0), Y[tr].max(0) - Y[tr].min(0)
Z = (Y - mn) / rg


def trig(x, d):
    return np.column_stack([np.ones_like(x)] + [f(np.pi * k * x) for k in range(1, d + 1) for f in (np.cos, np.sin)])


LAMS = 10.0 ** np.arange(-10, 3)


def fit(Phi):
    """Ridge fit on the training points; the penalty is chosen per compartment on the validation window [0.7, 0.8)."""
    e = lambda W, idx: np.sqrt(np.mean((Phi[idx] @ W - Z[idx]) ** 2, 0))
    X = Phi[tr]; best = None
    for lam in LAMS:
        W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Z[tr])
        v = e(W, va)
        best = (v, W) if best is None else (np.minimum(best[0], v), np.where(v < best[0], W, best[1]))
    W = best[1]
    return e(W, tr), e(W, te)


if __name__ == '__main__':
    rows = []
    for d in (1, 3, 5, 10, 15):
        a, b = fit(trig(s, d)); rows.append(dict(basis=f'trigonometric, degree {d}', n_features=2 * d + 1, train=a.mean(), extrap=b.mean(), extrap_E=b[4]))
    a, b = fit(np.column_stack([np.ones_like(s), s])); rows.append(dict(basis='linear in s', n_features=2, train=a.mean(), extrap=b.mean(), extrap_E=b[4]))
    rng = np.random.default_rng(7)
    A, Bv = [], []
    for _ in range(100):
        p = hqnn.init_feature_params('D', rng)
        w, bb = p[15:30], p[30:45]
        Phi = np.column_stack([np.ones_like(s)] + [np.tanh(wi * s + bi) for wi, bi in zip(w, bb)])
        a, b = fit(Phi); A.append(a); Bv.append(b)
    A, Bv = np.array(A), np.array(Bv)
    rows.append(dict(basis='15 tanh features (random, as initialized)', n_features=16, train=A.mean(), extrap=Bv.mean(), extrap_E=Bv[:, 4].mean()))
    T = pd.DataFrame(rows); T.to_csv('results_review4_fit.csv', index=False); print(T.round(4).to_string(index=False))
