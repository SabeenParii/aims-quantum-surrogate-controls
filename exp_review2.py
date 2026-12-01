"""Post hoc runs requested in the second pre-submission review (not part of the protocol).
TRF  fixed-frequency trigonometric layer f_j = a_j cos(k_j pi s + p_j) + c_j, k_j in {1, 2, 3}: the spectrum of Q0
     (Proposition 3.1), 45 parameters as every feature layer. All six settings, same seeds as the main runs.
LIN  the four main models on deterministic data with a linear output instead of the sigmoid (output ceiling check).
PRED the noisy-data runs of Q, Q0, TR, D, L and TRF retrained with the same seeds (training is deterministic) and their
     predictions on the whole grid stored, so that they can be scored against the deterministic trajectory.
LR   the four main models on deterministic data with learning rates 1e-3 and 1e-2 (3e-3 are the main runs); the rate of
     each model and split is chosen afterwards by the mean validation error over seeds.
Usage: python exp_review2.py part nparts"""
import inspect
import json
import os
import sys

import numpy as np

import exp_extra  # noqa: F401  (registers the linear layer L)
import experiment as E
import hqnn

_feat, _init = hqnn.features, hqnn.init_feature_params
KF = np.array([1 + (j % 3) for j in range(15)], float) * np.pi


def features(model, tau, p, gfeat=None):
    if model == 'TRF':
        a, ph, c = p[:15], p[15:30], p[30:45]
        z = np.outer(tau, KF) + ph
        f = a * np.cos(z) + c
        if gfeat is None:
            return f, None
        return f, np.concatenate([np.sum(gfeat * np.cos(z), 0), np.sum(gfeat * (-a * np.sin(z)), 0), gfeat.sum(0)])
    return _feat(model, tau, p, gfeat)


def init_feature_params(model, rng):
    if model == 'TRF':
        return np.concatenate([np.ones(15), rng.uniform(0, 2 * np.pi, 15), np.zeros(15)])
    return _init(model, rng)


hqnn.features, hqnn.init_feature_params = features, init_feature_params

_hf, _hb = hqnn.head_forward, hqnn.head_backward
LINEAR = {'on': False}


def head_forward(f, H):
    if not LINEAR['on']:
        return _hf(f, H)
    W1, b1, W2, b2, W3, b3 = H
    h1 = np.tanh(f @ W1 + b1); h2 = np.tanh(h1 @ W2 + b2); y = h2 @ W3 + b3
    return y, (f, h1, h2, y)


def head_backward(gy, cache, H):
    if not LINEAR['on']:
        return _hb(gy, cache, H)
    W1, b1, W2, b2, W3, b3 = H
    f, h1, h2, y = cache
    gz3 = gy
    gW3, gb3 = h2.T @ gz3, gz3.sum(0)
    gz2 = (gz3 @ W3.T) * (1 - h2 ** 2); gW2, gb2 = h1.T @ gz2, gz2.sum(0)
    gz1 = (gz2 @ W2.T) * (1 - h1 ** 2); gW1, gb1 = f.T @ gz1, gz1.sum(0)
    return [gW1, gb1, gW2, gb2, gW3, gb3], gz1 @ W1.T


hqnn.head_forward, hqnn.head_backward = head_forward, head_backward

# train() of experiment.py with one addition: the prediction on the whole grid (raw units) is stored
src = inspect.getsource(E.train)
src = src.replace("    out['feature_params'] = params[0].tolist()",
                  "    out['feature_params'] = params[0].tolist()\n"
                  "    fg, _ = feats(model, tau, params[0])\n"
                  "    out['pred_grid'] = (mn + (hqnn.head_forward(fg, params[1:])[0] - 0.05) / 0.90 * rg).tolist()")
assert 'pred_grid' in src
ns = dict(E.__dict__)
exec(src, ns)
train2 = ns['train']


def jobs():
    J = []
    for ds, dseed, _ in E.DS:                                   # TRF, all settings
        for kind in ('INT', 'EXT'):
            for s in (range(10) if ds == 'det' else range(5)):
                J.append(('trf', ds, dseed, kind, 'TRF', s, 3e-3))
    for kind in ('INT', 'EXT'):                                # LIN, deterministic
        for m in ('D', 'TR', 'Q0', 'Q'):
            for s in range(10):
                J.append(('lin', 'det', 0, kind, m, s, 3e-3))
    for ds, dseed, _ in E.DS:                                   # PRED, noisy data
        if ds == 'det':
            continue
        for kind in ('INT', 'EXT'):
            for m in ('D', 'TR', 'L', 'Q0', 'Q'):
                for s in range(5):
                    J.append(('pred', ds, dseed, kind, m, s, 3e-3))
    for lr in (1e-3, 1e-2):                                     # LR, deterministic
        for kind in ('INT', 'EXT'):
            for m in ('D', 'TR', 'Q0', 'Q'):
                for s in range(10):
                    J.append(('lr', 'det', 0, kind, m, s, lr))
    return J


if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_review2', exist_ok=True)
    data = {(d[0], d[1]): d[2] for d in E.DS}
    for i, (tag, ds, dseed, kind, model, s, lr) in enumerate(jobs()):
        if i % nparts != part:
            continue
        fn = f'runs_review2/{tag}_{ds}_{dseed}_{kind}_{model}_{s}_lr{lr:g}.json'
        if os.path.exists(fn):
            continue
        LINEAR['on'] = (tag == 'lin')
        r = train2(model, data[(ds, dseed)], kind, s, lr0=lr)
        r.update(dataset=ds, path=dseed, tag=tag, lr=lr, linear_output=LINEAR['on'])
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
