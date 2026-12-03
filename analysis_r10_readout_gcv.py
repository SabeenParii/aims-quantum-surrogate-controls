"""Check 2 of posthoc_r10_plan.txt: the ridge readouts of analysis_r7_readout.py and the fixed-basis fits of
analysis_review4_fit.py, with the penalty chosen per compartment on the training points alone, by generalized
cross-validation (GCV) and by leave-one-out cross-validation (LOO). Writes results_r10_readout_gcv.csv and
results_r10_fit_gcv.csv."""
import json
import numpy as np
import pandas as pd
import experiment as E
import hqnn
from analysis_r7_readout import featmat, readout as readout_val, Y, s, LAMS
from analysis_review4_fit import trig, fit as fit_val


def fit_crit(Phi, kind, crit):
    tr, va, te = E.split(kind)
    mn, rg = Y[tr].min(0), Y[tr].max(0) - Y[tr].min(0)
    Z = (Y - mn) / rg
    X, Zt = Phi[tr], Z[tr]
    U, sv, Vt = np.linalg.svd(X, full_matrices=False)
    best = None
    for lam in LAMS:
        d = sv / (sv ** 2 + lam)
        W = Vt.T @ (d[:, None] * (U.T @ Zt))
        R = Zt - X @ W
        h = np.sum(U ** 2 * (sv ** 2 / (sv ** 2 + lam)), 1)
        if crit == 'GCV':
            c = len(tr) * np.sum(R ** 2, 0) / (len(tr) - h.sum()) ** 2
        else:
            c = np.mean((R / (1 - np.minimum(h, 1 - 1e-12))[:, None]) ** 2, 0)
        best = (c, W) if best is None else (np.minimum(best[0], c), np.where(c < best[0], W, best[1]))
    W = best[1]
    e = lambda idx: np.sqrt(np.mean((Phi[idx] @ W - Z[idx]) ** 2, 0))
    return e(tr), e(te)


if __name__ == '__main__':
    rows = []
    gens = dict(zip(('Q', 'Q0', 'TR', 'D'), [np.random.default_rng(g) for g in np.random.SeedSequence(20261207).spawn(4)]))
    for model, rng in gens.items():
        draws = [hqnn.init_feature_params(model, rng) for _ in range(100)]
        for kind in ('INT', 'EXT'):
            F = [featmat(model, p) for p in draws]
            for crit in ('validation', 'GCV', 'LOO'):
                R = np.array([readout_val(Phi, kind) if crit == 'validation' else tuple(x.mean() for x in fit_crit(Phi, kind, crit)) for Phi in F])
                rows.append(dict(features='random, as initialized', model=model, split=kind, criterion=crit, n=len(R), train=R[:, 0].mean(),
                                 test=R[:, 1].mean(), test_median=np.median(R[:, 1]), test_q10=np.quantile(R[:, 1], .1), test_q90=np.quantile(R[:, 1], .9)))
    for model in ('Q', 'Q0', 'TR', 'D'):
        for kind in ('INT', 'EXT'):
            F, net = [], []
            for seed in range(10):
                r = json.load(open(f'runs/det_0_{kind}_{model}_{seed}.json'))
                F.append(featmat(model, np.array(r['feature_params']))); net.append(r['test_macro_nrmse'])
            for crit in ('validation', 'GCV', 'LOO'):
                R = np.array([readout_val(Phi, kind) if crit == 'validation' else tuple(x.mean() for x in fit_crit(Phi, kind, crit)) for Phi in F])
                rows.append(dict(features='trained (main runs)', model=model, split=kind, criterion=crit, n=len(R), train=R[:, 0].mean(),
                                 test=R[:, 1].mean(), test_median=np.median(R[:, 1]), test_q10=np.quantile(R[:, 1], .1), test_q90=np.quantile(R[:, 1], .9),
                                 network_test=np.mean(net)))
    T = pd.DataFrame(rows); T.to_csv('results_r10_readout_gcv.csv', index=False)
    pd.set_option('display.width', 220); print(T.round(4).to_string(index=False))

    rows = []
    bases = [(f'trigonometric, degree {d}', trig(s, d)) for d in (1, 3, 5, 10, 15)] + [('linear in s', np.column_stack([np.ones_like(s), s]))]
    for name, Phi in bases:
        for crit in ('validation', 'GCV', 'LOO'):
            a, b = fit_val(Phi) if crit == 'validation' else fit_crit(Phi, 'EXT', crit)
            rows.append(dict(basis=name, criterion=crit, train=a.mean(), extrap=b.mean(), extrap_E=b[4]))
    rng = np.random.default_rng(7)
    P = [hqnn.init_feature_params('D', rng) for _ in range(100)]
    Ph = [np.column_stack([np.ones_like(s)] + [np.tanh(wi * s + bi) for wi, bi in zip(p[15:30], p[30:45])]) for p in P]
    for crit in ('validation', 'GCV', 'LOO'):
        AB = [fit_val(Phi) if crit == 'validation' else fit_crit(Phi, 'EXT', crit) for Phi in Ph]
        A = np.array([x[0] for x in AB]); B = np.array([x[1] for x in AB])
        rows.append(dict(basis='15 tanh features (random, as initialized)', criterion=crit, train=A.mean(), extrap=B.mean(), extrap_E=B[:, 4].mean()))
    T = pd.DataFrame(rows); T.to_csv('results_r10_fit_gcv.csv', index=False); print(T.round(4).to_string(index=False))
