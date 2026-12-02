"""Post hoc trainable input scaling (posthoc_scaling_plan.txt). Usage: python exp_scaling.py PART NPARTS"""
import json, os, sys
import numpy as np
import experiment as X
import hqnn, fastqs

_feats = X.feats
def feats(model, tau, p, g=None):
    return fastqs.feats_grad(tau, p, g, True) if model == 'QS' else _feats(model, tau, p, g)
X.feats = feats
_init = hqnn.init_feature_params
def init(model, rng):
    return np.concatenate([rng.uniform(0, 2 * np.pi, 45), np.ones(15)]) if model == 'QS' else _init(model, rng)
hqnn.init_feature_params = init

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_scaling', exist_ok=True)
    data = {(d[0], d[1]): d[2] for d in X.DS}
    jobs = [('det', 0, kind, 'QS', s) for kind in ('INT', 'EXT') for s in range(10)]
    for i, (ds, dseed, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_scaling/{ds}_{dseed}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = X.train(model, data[(ds, dseed)], kind, s)
        r.update(dataset=ds, path=dseed)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
