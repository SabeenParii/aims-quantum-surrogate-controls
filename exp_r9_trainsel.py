"""Check 3 of posthoc_r9_plan.txt: positive control with model selection by the training loss.
Usage: python exp_r9_trainsel.py PART NPARTS"""
import inspect, json, os, sys, time
import numpy as np
import experiment as X
import hqnn

_init = hqnn.init_feature_params
src = inspect.getsource(X.train)
old = "        fv, _ = feats(model, tau[va], params[0])\n        vl = np.mean((hqnn.head_forward(fv, params[1:])[0] - Yn[va]) ** 2)\n"
new = ("        fv, _ = feats(model, t_all, params[0])\n        yv = hqnn.head_forward(fv, params[1:])[0]\n"
       "        vl = float(np.mean((yv[:n] - Yn[tr]) ** 2) + 10.0 * np.mean((yv[n] - Yn[0]) ** 2))\n")
assert src.count(old) == 1
ns = dict(X.__dict__); exec(src.replace(old, new), ns); train_ts = ns['train']

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_trainsel', exist_ok=True)
    Y = np.load('runs_osc/data.npy')
    jobs = [(kind, m, s) for kind in ('INT', 'EXT') for m in ('D', 'TR', 'TRW', 'Q0', 'Q') for s in range(10)]
    for i, (kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_trainsel/osc_0_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        hqnn.init_feature_params = (lambda m, rng: np.concatenate([np.ones(15), rng.uniform(0, 6 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
                                    if m == 'TR' else _init(m, rng)) if model == 'TRW' else _init
        ns['hqnn'].init_feature_params = hqnn.init_feature_params
        r = train_ts('TR' if model == 'TRW' else model, Y, kind, s)
        r.update(model=model, dataset='osc', path=0, selection='training loss')
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), round(r['train_macro_r2'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
