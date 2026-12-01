"""Post hoc: 15 additional sample paths per noise level (path seeds 1005-1019 and 2005-2019), same training,
splits and model seeds 0-4 as the prespecified runs. Writes runs_paths20/. Usage: python exp_paths20.py PART NPARTS"""
import json, os, sys
import numpy as np
import experiment as E

MODELS = ('D', 'TR', 'Q', 'Q0', 'QF', 'QF0')
jobs = []
for sigma, base in ((0.1, 1000), (0.3, 2000)):
    for k in range(5, 20):
        for kind in ('INT', 'EXT'):
            for model in MODELS:
                for s in range(5):
                    jobs.append((sigma, base + k, kind, model, s))
if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_paths20', exist_ok=True)
    cache = {}
    for i, (sigma, pseed, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        ds = f's{sigma}'
        fn = f'runs_paths20/{ds}_{pseed}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        if pseed not in cache:
            cache[pseed] = E.stochastic(sigma, pseed)
        r = E.train(model, cache[pseed], kind, s)
        r.update(dataset=ds, path=pseed)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
