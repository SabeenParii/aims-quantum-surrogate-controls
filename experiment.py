"""Data generation, splits, training and evaluation, as fixed in protocol.txt."""
import json
import os
import sys
import time

import numpy as np
from scipy.integrate import solve_ivp

import fastq
import fastqf
import hqnn

PAR = dict(L1=14000, L2=80, L3=90, b1=0.01, b2=0.034, f1=0.03, f2=0.4, f3=0.01, p1=0.03, p2=0.3,
           t1=0.03, t2=0.1, t3=0.2, m1=0.0256, m2=0.0256, m3=0.0256)
Y0 = np.array([50000., 2000., 1000., 5000., 500.])
T, N = 100.0, 1024
TGRID = np.linspace(0, T, N + 1)
NAMES = ['X', 'B', 'C', 'R', 'E']


def drift(y, p=PAR):
    X, B, C, R, E = y
    return np.array([
        p['L1'] - (p['f1'] + p['b2']) * X,
        p['L2'] + p['b2'] * X + p['p1'] * R - (p['f2'] + p['b1'] + p['t1'] + p['m1']) * B,
        p['L3'] + p['b1'] * B + p['p2'] * R - (p['f3'] + p['t2'] + p['m2']) * C,
        p['f1'] * X + p['f2'] * B + p['f3'] * C - (p['p1'] + p['p2'] + p['t3']) * R,
        p['t1'] * B + p['t2'] * C + p['t3'] * R - p['m3'] * E])


def deterministic():
    sol = solve_ivp(lambda t, y: drift(y), (0, T), Y0, t_eval=TGRID, method='LSODA', rtol=1e-10, atol=1e-8)
    return sol.y.T


def stochastic(sigma, seed):
    rng = np.random.default_rng(seed)
    dt = T / N
    Y = np.zeros((N + 1, 5))
    Y[0] = Y0
    for i in range(N):
        dW = rng.normal(0, np.sqrt(dt), 5)
        Y[i + 1] = np.maximum(Y[i] + drift(Y[i]) * dt + sigma * Y[i] * dW, 0.0)
    return Y


def datasets():
    out = [('det', 0, deterministic())]
    for sigma, base in ((0.1, 1000), (0.3, 2000)):
        for k in range(5):
            out.append((f's{sigma}', base + k, stochastic(sigma, base + k)))
    return out


def pick(idx, n=129):
    if len(idx) <= n:
        return idx
    return idx[np.unique(np.round(np.linspace(0, len(idx) - 1, n)).astype(int))]


def split(kind):
    tau = TGRID / T
    if kind == 'INT':
        test = np.where((tau >= 0.40) & (tau < 0.60))[0]
        val = np.where((tau >= 0.20) & (tau < 0.30))[0]
        cand = np.where((tau < 0.20) | ((tau >= 0.30) & (tau < 0.40)) | (tau >= 0.60))[0]
    else:
        test = np.where(tau >= 0.80)[0]
        val = np.where((tau >= 0.70) & (tau < 0.80))[0]
        cand = np.where(tau < 0.70)[0]
    tr = pick(cand)
    if 0 not in tr:
        tr = np.concatenate([[0], tr[1:]])
    return tr, val, test


def feats(model, tau, p, g=None):
    if model == 'Q':
        return fastq.feats_grad(tau, p, g, True)
    if model == 'Q0':
        return fastq.feats_grad(tau, p, g, False)
    if model == 'QF':
        return fastqf.feats_grad(tau, p, g, True)
    if model == 'QF0':
        return fastqf.feats_grad(tau, p, g, False)
    return hqnn.features(model, tau, p, g)


def train(model, Yraw, kind, seed, max_ep=5000, lr0=3e-3):
    rng = np.random.default_rng(seed)
    tau = TGRID / T
    tr, va, te = split(kind)
    mn = Yraw[tr].min(0)
    rg = np.maximum(Yraw[tr].max(0) - mn, 1e-12)
    norm = lambda y: 0.05 + 0.90 * (y - mn) / rg
    Yn = norm(Yraw)
    p = hqnn.init_feature_params('Q' if model in ('QF', 'QF0') else model, rng)
    H = hqnn.init_head(rng)
    params = [p] + H
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    lr, b1, b2, eps = lr0, 0.9, 0.999, 1e-8
    best, best_params, since, since_lr, ep_best = np.inf, None, 0, 0, 0
    t_all = np.concatenate([tau[tr], [0.0]])
    t0 = time.time()
    for ep in range(1, max_ep + 1):
        f, _ = feats(model, t_all, params[0])
        yhat, cache = hqnn.head_forward(f, params[1:])
        n = len(tr)
        r = yhat[:n] - Yn[tr]
        r0 = yhat[n] - Yn[0]
        gy = np.zeros_like(yhat)
        gy[:n] = 2 * r / r.size
        gy[n] = 10.0 * 2 * r0 / r0.size
        gH, gf = hqnn.head_backward(gy, cache, params[1:])
        _, gp = feats(model, t_all, params[0], gf)
        grads = [gp] + gH
        gn = np.sqrt(sum(np.sum(g ** 2) for g in grads))
        if gn > 5.0:
            grads = [g * 5.0 / gn for g in grads]
        for i, g in enumerate(grads):
            m[i] = b1 * m[i] + (1 - b1) * g
            v[i] = b2 * v[i] + (1 - b2) * g * g
            mh = m[i] / (1 - b1 ** ep)
            vh = v[i] / (1 - b2 ** ep)
            params[i] = params[i] - lr * mh / (np.sqrt(vh) + eps)
        fv, _ = feats(model, tau[va], params[0])
        vl = np.mean((hqnn.head_forward(fv, params[1:])[0] - Yn[va]) ** 2)
        if vl < best - 1e-12:
            best, best_params, since, since_lr, ep_best = vl, [x.copy() for x in params], 0, 0, ep
        else:
            since += 1
            since_lr += 1
            if since_lr >= 250 and lr > 1e-5:
                lr, since_lr = max(lr * 0.5, 1e-5), 0
            if since >= 750:
                break
    params = best_params
    out = dict(model=model, kind=kind, seed=seed, epochs=ep, best_epoch=ep_best, best_val=float(best),
               seconds=time.time() - t0, finite=bool(np.all(np.isfinite(params[0]))))
    for name, idx in (('train', tr), ('val', va), ('test', te)):
        f, _ = feats(model, tau[idx], params[0])
        yh = hqnn.head_forward(f, params[1:])[0]
        yhat = mn + (yh - 0.05) / 0.90 * rg
        err = yhat - Yraw[idx]
        rmse = np.sqrt(np.mean(err ** 2, 0))
        nrmse = rmse / rg
        r2 = 1 - np.sum(err ** 2, 0) / np.maximum(np.sum((Yraw[idx] - Yraw[idx].mean(0)) ** 2, 0), 1e-12)
        out[f'{name}_nrmse'] = nrmse.tolist()
        out[f'{name}_r2'] = r2.tolist()
        out[f'{name}_macro_nrmse'] = float(nrmse.mean())
        out[f'{name}_macro_r2'] = float(r2.mean())
    out['feature_params'] = params[0].tolist()
    return out


def plan(models=('Q', 'Q0', 'TR', 'D')):
    jobs = []
    for ds, dseed, _ in [(d[0], d[1], None) for d in DS]:
        seeds = range(10) if ds == 'det' else range(5)
        for kind in ('INT', 'EXT'):
            for model in models:
                for s in seeds:
                    jobs.append((ds, dseed, kind, model, s))
    return jobs


DS = datasets()


if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    models = ('QF', 'QF0') if len(sys.argv) > 3 and sys.argv[3] == 'amend1' else ('Q', 'Q0', 'TR', 'D')
    os.makedirs('runs', exist_ok=True)
    data = {(d[0], d[1]): d[2] for d in DS}
    np.savez_compressed('runs/data.npz', **{f'{k[0]}_{k[1]}': v for k, v in data.items()}, t=TGRID)
    jobs = plan(models)
    for i, (ds, dseed, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs/{ds}_{dseed}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = train(model, data[(ds, dseed)], kind, s)
        r.update(dataset=ds, path=dseed)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
