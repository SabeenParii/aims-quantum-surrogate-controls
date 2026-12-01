"""Post hoc checks requested in the pre-submission review (not part of the protocol).
L: linear feature layer f_j(s) = w_j s + b_j (30 parameters, 1,139 in total). Because the first head layer is affine,
   this is equivalent to feeding s directly into the shared head.
alt: the four main models on deterministic data from a second initial state."""
import json, os, sys
import numpy as np
from scipy.integrate import solve_ivp
import hqnn, experiment as E

_feat, _init = hqnn.features, hqnn.init_feature_params
def features(model, tau, p, gfeat=None):
    if model == 'L':
        w, b = p[:15], p[15:]
        f = np.outer(tau, w) + b
        if gfeat is None:
            return f, None
        return f, np.concatenate([(gfeat * tau[:, None]).sum(0), gfeat.sum(0)])
    return _feat(model, tau, p, gfeat)
def init_feature_params(model, rng):
    if model == 'L':
        return np.concatenate([rng.normal(0, 3.0, 15), rng.normal(0, 1.0, 15)])
    return _init(model, rng)
hqnn.features, hqnn.init_feature_params = features, init_feature_params

Y0_ALT = np.array([30000., 6000., 3000., 2000., 1000.])
def det_alt():
    sol = solve_ivp(lambda t, y: E.drift(y), (0, E.T), Y0_ALT, t_eval=E.TGRID, method='LSODA', rtol=1e-10, atol=1e-8)
    return sol.y.T

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_extra', exist_ok=True)
    data = {(d[0], d[1]): d[2] for d in E.DS}
    data[('detalt', 0)] = det_alt()
    jobs = [j for j in E.plan(('L',))]
    jobs += [('detalt', 0, k, m, s) for k in ('INT', 'EXT') for m in ('L', 'TR', 'D', 'Q0', 'Q') for s in range(10)]
    for i, (ds, dseed, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_extra/{ds}_{dseed}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = E.train(model, data[(ds, dseed)], kind, s)
        r.update(dataset=ds, path=dseed)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
