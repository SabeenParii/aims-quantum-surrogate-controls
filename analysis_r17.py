"""Post hoc (r17): training R^2 of every model in every setting, and condition number of the
feature matrix on the training points (deterministic data, both splits)."""
import glob, json
import numpy as np
import experiment as E
rows = []
for f in sorted(glob.glob('runs/*.json')):
    r = json.load(open(f)); rows.append(r)
import collections
g = collections.defaultdict(list)
for r in rows:
    g[(r['dataset'], r['kind'], r['model'])].append(r['train_macro_r2'])
with open('results_r17_trainr2.csv', 'w') as fh:
    fh.write('dataset,split,model,n,mean,median,min\n')
    for k in sorted(g):
        v = np.array(g[k]); fh.write(f'{k[0]},{k[1]},{k[2]},{len(v)},{v.mean():.4f},{np.median(v):.4f},{v.min():.4f}\n')
tau = E.TGRID / E.T
with open('results_r17_cond.csv', 'w') as fh:
    fh.write('split,model,median_cond,min_cond,max_cond\n')
    for kind in ('INT', 'EXT'):
        tr, _, _ = E.split(kind)
        for m in ('Q', 'Q0', 'TR', 'D', 'QF', 'QF0'):
            c = []
            for s in range(10):
                p = np.array(json.load(open(f'runs/det_0_{kind}_{m}_{s}.json'))['feature_params'])
                F, _ = E.feats(m, tau[tr], p)
                F = np.column_stack([np.ones(len(tr)), F])
                c.append(np.linalg.cond(F))
            c = np.array(c)
            fh.write(f'{kind},{m},{np.median(c):.3g},{c.min():.3g},{c.max():.3g}\n')
