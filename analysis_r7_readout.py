"""Post hoc check 1 of posthoc_r7_plan.txt: ridge readouts of fixed features (random features as initialized, and the trained
features of the ten deterministic main runs). Writes results_r7_readout.csv."""
import glob, json
import numpy as np
import pandas as pd
import experiment as E
import fastq
import hqnn

Y = E.deterministic(); s = E.TGRID / E.T
LAMS = 10.0 ** np.arange(-10, 3)


def featmat(model, p):
    if model in ('Q', 'Q0'):
        f, _ = fastq.feats_grad(s, p, None, model == 'Q')
    else:
        f, _ = hqnn.features(model, s, p)
    return np.column_stack([np.ones_like(s), f])


def readout(Phi, kind):
    tr, va, te = E.split(kind)
    mn, rg = Y[tr].min(0), Y[tr].max(0) - Y[tr].min(0)
    Z = (Y - mn) / rg
    e = lambda W, idx: np.sqrt(np.mean((Phi[idx] @ W - Z[idx]) ** 2, 0))
    X = Phi[tr]; best = None
    for lam in LAMS:
        W = np.linalg.lstsq(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Z[tr], rcond=None)[0]
        v = e(W, va)
        best = (v, W) if best is None else (np.minimum(best[0], v), np.where(v < best[0], W, best[1]))
    W = best[1]
    return e(W, tr).mean(), e(W, te).mean()


if __name__ == '__main__':
    rows = []
    gens = dict(zip(('Q', 'Q0', 'TR', 'D'), [np.random.default_rng(g) for g in np.random.SeedSequence(20261207).spawn(4)]))
    for model, rng in gens.items():
        draws = [hqnn.init_feature_params(model, rng) for _ in range(100)]
        for kind in ('INT', 'EXT'):
            R = np.array([readout(featmat(model, p), kind) for p in draws])
            rows.append(dict(features='random, as initialized', model=model, split=kind, n=len(R), train=R[:, 0].mean(), test=R[:, 1].mean(),
                             test_median=np.median(R[:, 1]), test_q10=np.quantile(R[:, 1], .1), test_q90=np.quantile(R[:, 1], .9)))
    for model in ('Q', 'Q0', 'TR', 'D'):
        for kind in ('INT', 'EXT'):
            R = []
            for seed in range(10):
                r = json.load(open(f'runs/det_0_{kind}_{model}_{seed}.json'))
                R.append(readout(featmat(model, np.array(r['feature_params'])), kind) + (r['test_macro_nrmse'],))
            R = np.array(R)
            rows.append(dict(features='trained (main runs)', model=model, split=kind, n=len(R), train=R[:, 0].mean(), test=R[:, 1].mean(),
                             test_median=np.median(R[:, 1]), test_q10=np.quantile(R[:, 1], .1), test_q90=np.quantile(R[:, 1], .9),
                             network_test=R[:, 2].mean()))
    T = pd.DataFrame(rows); T.to_csv('results_r7_readout.csv', index=False)
    pd.set_option('display.width', 200); print(T.round(4).to_string(index=False))
