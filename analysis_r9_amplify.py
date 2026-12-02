"""Check 1 of posthoc_r9_plan.txt: amplification constant A(s) of feature spans by linear programming."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import experiment as E
import fastq
import hqnn

s_all = E.TGRID / E.T
tr, va, te = E.split('EXT')
S = np.r_[s_all[tr], 0.8, 1.0]


def fmat(model, p, s):
    if model in ('Q', 'Q0'):
        f, _ = fastq.feats_grad(s, p, None, model == 'Q')
    else:
        f, _ = hqnn.features(model, s, p)
    return np.column_stack([np.ones_like(s), f])


def amp(Phi_tr, phi_s):
    n = Phi_tr.shape[1]
    Aub = np.vstack([Phi_tr, -Phi_tr]); bub = np.ones(2 * len(Phi_tr))
    out = 0.0
    for sign in (1, -1):
        r = linprog(-sign * phi_s, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * n, method='highs')
        out = max(out, -r.fun if r.status == 0 else np.inf)
    return out


rows = []
gens = dict(zip(('Q', 'Q0', 'TR', 'D'), [np.random.default_rng(g) for g in np.random.SeedSequence(20261207).spawn(4)]))
for model, rng in gens.items():
    for k in range(100):
        p = hqnn.init_feature_params(model, rng)
        Phi = fmat(model, p, S); P = Phi[:len(tr)]
        rows.append(dict(features='random', model=model, draw=k, A08=amp(P, Phi[-2]), A1=amp(P, Phi[-1])))
    for seed in range(10):
        p = np.array(json.load(open(f'runs/det_0_EXT_{model}_{seed}.json'))['feature_params'])
        Phi = fmat(model, p, S); P = Phi[:len(tr)]
        rows.append(dict(features='trained', model=model, draw=seed, A08=amp(P, Phi[-2]), A1=amp(P, Phi[-1])))
for name, d in (('trig degree 15', 15), ('trig degree 3', 3)):
    B = lambda s: np.column_stack([np.ones_like(s)] + [g(k * np.pi * s) for k in range(1, d + 1) for g in (np.cos, np.sin)])
    Phi = B(S); rows.append(dict(features='reference', model=name, draw=0, A08=amp(Phi[:len(tr)], Phi[-2]), A1=amp(Phi[:len(tr)], Phi[-1])))
Phi = np.column_stack([np.ones_like(S), S]); rows.append(dict(features='reference', model='line in s', draw=0, A08=amp(Phi[:len(tr)], Phi[-2]), A1=amp(Phi[:len(tr)], Phi[-1])))
D = pd.DataFrame(rows); D.to_csv('results_r9_amplify_all.csv', index=False)
T = D.groupby(['features', 'model']).agg(A1_median=('A1', 'median'), A1_q10=('A1', lambda x: x.quantile(.1)), A1_q90=('A1', lambda x: x.quantile(.9)),
                                         A08_median=('A08', 'median'), n=('A1', 'size')).reset_index()
T.to_csv('results_r9_amplify.csv', index=False); pd.set_option('display.width', 200); print(T.to_string(index=False))
