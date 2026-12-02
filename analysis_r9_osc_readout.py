"""Check 2 of posthoc_r9_plan.txt: ridge readouts on the forced model, including an oracle with the forcing frequency."""
import glob, json
import numpy as np
import pandas as pd
import experiment as E
import fastq
import hqnn

Y = np.load('runs_osc/data.npy'); s = E.TGRID / E.T
LAMS = 10.0 ** np.arange(-10, 3)
_init = hqnn.init_feature_params


def init(model, rng):
    if model == 'TRW':
        return np.concatenate([np.ones(15), rng.uniform(0, 6 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
    return _init(model, rng)


def featmat(model, p):
    if model in ('Q', 'Q0'):
        f, _ = fastq.feats_grad(s, p, None, model == 'Q')
    else:
        f, _ = hqnn.features('TR' if model == 'TRW' else model, s, p)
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


rows = []
gens = dict(zip(('Q', 'Q0', 'TR', 'TRW', 'D'), [np.random.default_rng(g) for g in np.random.SeedSequence(20261211).spawn(5)]))
for model, rng in gens.items():
    draws = [init(model, rng) for _ in range(100)]
    for kind in ('INT', 'EXT'):
        R = np.array([readout(featmat(model, p), kind) for p in draws])
        rows.append(dict(features='random', model=model, split=kind, train=R[:, 0].mean(), test=R[:, 1].mean(), test_median=np.median(R[:, 1])))
for model in ('Q', 'Q0', 'TR', 'TRW', 'D'):
    for kind in ('INT', 'EXT'):
        R = []
        for seed in range(10):
            fn = f'runs_trw/osc_0_{kind}_TRW_{seed}.json' if model == 'TRW' else f'runs_osc/osc_0_{kind}_{model}_{seed}.json'
            r = json.load(open(fn))
            R.append(readout(featmat(model, np.array(r['feature_params'])), kind) + (r['test_macro_nrmse'], r['train_macro_r2']))
        R = np.array(R)
        rows.append(dict(features='trained', model=model, split=kind, train=R[:, 0].mean(), test=R[:, 1].mean(), test_median=np.median(R[:, 1]),
                         network_test=R[:, 2].mean(), network_train_r2=R[:, 3].mean()))
for kind in ('INT', 'EXT'):
    Phi = np.column_stack([np.ones_like(s), np.cos(4 * np.pi * s), np.sin(4 * np.pi * s)])
    tr_e, te_e = readout(Phi, kind)
    rows.append(dict(features='oracle', model='1, cos 4 pi s, sin 4 pi s', split=kind, train=tr_e, test=te_e, test_median=te_e))
T = pd.DataFrame(rows); T.to_csv('results_r9_osc_readout.csv', index=False); pd.set_option('display.width', 200); print(T.round(4).to_string(index=False))
