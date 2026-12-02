"""Post hoc check 3 of posthoc_r7_plan.txt: TR with frequencies initialized on [0, 6 pi) (TRW) on the forced model.
Usage: python exp_r7_trw.py PART NPARTS"""
import json, os, sys
import numpy as np
import experiment as X
import hqnn

_init = hqnn.init_feature_params


def init_wide(model, rng):
    if model == 'TR':
        return np.concatenate([np.ones(15), rng.uniform(0, 6 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
    return _init(model, rng)


hqnn.init_feature_params = init_wide

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_trw', exist_ok=True)
    Y = np.load('runs_osc/data.npy')
    jobs = [(kind, s) for kind in ('INT', 'EXT') for s in range(10)]
    for i, (kind, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_trw/osc_0_{kind}_TRW_{s}.json'
        if os.path.exists(fn):
            continue
        r = X.train('TR', Y, kind, s)
        r.update(model='TRW', dataset='osc', path=0)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
