"""Post hoc longer training (posthoc_longtrain_plan.txt). Usage: python exp_longtrain.py PART NPARTS"""
import json, os, sys
import experiment as X

if __name__ == '__main__':
    part, nparts = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('runs_long', exist_ok=True)
    data = {(d[0], d[1]): d[2] for d in X.DS}
    jobs = [('det', 0, kind, m, s) for kind in ('INT', 'EXT') for m in ('Q', 'QF', 'D', 'TR') for s in range(10)]
    for i, (ds, dseed, kind, model, s) in enumerate(jobs):
        if i % nparts != part:
            continue
        fn = f'runs_long/{ds}_{dseed}_{kind}_{model}_{s}.json'
        if os.path.exists(fn):
            continue
        r = X.train(model, data[(ds, dseed)], kind, s, max_ep=20000)
        r.update(dataset=ds, path=dseed)
        json.dump(r, open(fn, 'w'))
        print(i, fn, round(r['test_macro_nrmse'], 4), r['epochs'], round(r['seconds'], 1), flush=True)
