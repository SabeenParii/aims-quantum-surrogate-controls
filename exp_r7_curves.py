"""Post hoc check 2 of posthoc_r7_plan.txt: repeat the 80 deterministic main runs of Q, Q0, TR and D with the training and
validation losses recorded every 10 epochs. Same code as experiment.train apart from the recording.
Usage: python exp_r7_curves.py PART NPARTS"""
import json, os, sys, time
import numpy as np
import experiment as X
import hqnn


def train_curves(model, Yraw, kind, seed, max_ep=5000, lr0=3e-3):
    rng = np.random.default_rng(seed)
    tau = X.TGRID / X.T
    tr, va, te = X.split(kind)
    mn = Yraw[tr].min(0)
    rg = np.maximum(Yraw[tr].max(0) - mn, 1e-12)
    Yn = 0.05 + 0.90 * (Yraw - mn) / rg
    p = hqnn.init_feature_params(model, rng)
    H = hqnn.init_head(rng)
    params = [p] + H
    m = [np.zeros_like(x) for x in params]
    v = [np.zeros_like(x) for x in params]
    lr, b1, b2, eps = lr0, 0.9, 0.999, 1e-8
    best, best_params, since, since_lr, ep_best = np.inf, None, 0, 0, 0
    t_all = np.concatenate([tau[tr], [0.0]])
    hist = []
    for ep in range(1, max_ep + 1):
        f, _ = X.feats(model, t_all, params[0])
        yhat, cache = hqnn.head_forward(f, params[1:])
        n = len(tr)
        r = yhat[:n] - Yn[tr]
        r0 = yhat[n] - Yn[0]
        loss = float(np.mean(r ** 2) + 10.0 * np.mean(r0 ** 2))
        gy = np.zeros_like(yhat)
        gy[:n] = 2 * r / r.size
        gy[n] = 10.0 * 2 * r0 / r0.size
        gH, gf = hqnn.head_backward(gy, cache, params[1:])
        _, gp = X.feats(model, t_all, params[0], gf)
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
        fv, _ = X.feats(model, tau[va], params[0])
        vl = np.mean((hqnn.head_forward(fv, params[1:])[0] - Yn[va]) ** 2)
        if ep == 1 or ep % 10 == 0:
            hist.append((ep, loss, float(vl)))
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
    f, _ = X.feats(model, tau[te], params[0])
    yh = hqnn.head_forward(f, params[1:])[0]
    yhat = mn + (yh - 0.05) / 0.90 * rg
    test = float((np.sqrt(np.mean((yhat - Yraw[te]) ** 2, 0)) / rg).mean())
    return dict(model=model, kind=kind, seed=seed, epochs=ep, best_epoch=ep_best, test_macro_nrmse=test, history=hist)


if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_curves', exist_ok=True)
    Y = X.deterministic()
    jobs = [(kind, m, s) for kind in ('INT', 'EXT') for m in ('Q', 'Q0', 'TR', 'D') for s in range(10)]
    for i, (kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_curves/det_0_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        t0 = time.time()
        r = train_curves(model, Y, kind, s)
        ref = json.load(open(f'runs/det_0_{kind}_{model}_{s}.json'))['test_macro_nrmse']
        r['reproduced'] = bool(abs(r['test_macro_nrmse'] - ref) < 1e-8)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['reproduced'], round(time.time() - t0, 1), flush=True)
