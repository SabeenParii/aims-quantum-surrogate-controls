"""Check 1 of posthoc_r18_plan.txt: noisy main data with model selection by the training loss.
Usage: python exp_r18_noisysel.py PART NPARTS"""
import json, os, sys
import numpy as np
import experiment as X
from exp_r9_trainsel import train_ts

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_noisysel', exist_ok=True)
    data = {(d[0], d[1]): d[2] for d in X.DS}
    jobs = [(ds, ps, kind, m, s) for (ds, ps) in sorted(data) if ds != 'det' for kind in ('INT', 'EXT')
            for m in ('D', 'TR', 'Q0', 'Q', 'QF', 'QF0') for s in range(5)]
    assert len(jobs) == 600, len(jobs)
    for i, (ds, ps, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_noisysel/{ds}_{ps}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = train_ts(model, data[(ds, ps)], kind, s)
        r.update(model=model, dataset=ds, path=ps, selection='training loss')
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), round(r['train_macro_r2'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
