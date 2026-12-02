"""Post hoc positive control for the spectral check (posthoc_oscillation_plan.txt). Usage: python exp_oscillation.py PART NPARTS"""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp
import experiment as X

PERIOD, AMP = 50.0, 0.5


def forced(t, y):
    p = dict(X.PAR); p['L1'] = X.PAR['L1'] * (1 + AMP * np.sin(2 * np.pi * t / PERIOD))
    return X.drift(y, p)


def trajectory():
    p = X.PAR
    A = np.array([[-(p['f1'] + p['b2']), 0, 0, 0, 0],
                  [p['b2'], -(p['f2'] + p['b1'] + p['t1'] + p['m1']), 0, p['p1'], 0],
                  [0, p['b1'], -(p['f3'] + p['t2'] + p['m2']), p['p2'], 0],
                  [p['f1'], p['f2'], p['f3'], -(p['p1'] + p['p2'] + p['t3']), 0],
                  [0, p['t1'], p['t2'], p['t3'], -p['m3']]])
    xstar = -np.linalg.solve(A, np.array([p['L1'], p['L2'], p['L3'], 0, 0]))
    burn = solve_ivp(forced, (0, 40 * PERIOD), xstar, method='LSODA', rtol=1e-10, atol=1e-8)
    y0 = burn.y[:, -1]
    sol = solve_ivp(lambda t, y: forced(t + 40 * PERIOD, y), (0, X.T), y0, t_eval=X.TGRID, method='LSODA', rtol=1e-10, atol=1e-8)
    return sol.y.T


if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_osc', exist_ok=True)
    Y = trajectory()
    np.save('runs_osc/data.npy', Y)
    jobs = [('osc', 0, kind, m, s) for kind in ('INT', 'EXT') for m in ('Q', 'Q0', 'D', 'TR') for s in range(10)]
    for i, (ds, dseed, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_osc/{ds}_{dseed}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = X.train(model, Y, kind, s)
        r.update(dataset=ds, path=dseed)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
