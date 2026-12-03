"""Check 1 of posthoc_r10_plan.txt: deterministic main data with model selection by the training loss.
Usage: python exp_r10_detsel.py PART NPARTS"""
import json, os, sys
import numpy as np
import experiment as X
from exp_r9_trainsel import train_ts

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_detsel', exist_ok=True)
    Y = X.deterministic()
    jobs = [(kind, m, s) for kind in ('EXT', 'INT') for m in ('D', 'TR', 'Q0', 'Q') for s in range(10)]
    for i, (kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_detsel/det_0_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = train_ts(model, Y, kind, s)
        r.update(model=model, dataset='det', path=0, selection='training loss')
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), round(r['train_macro_r2'], 4), r['epochs'], r['best_epoch'], round(r['seconds'], 1), flush=True)
