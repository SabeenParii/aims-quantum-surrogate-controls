"""Analysis of the post hoc runs of exp_review2.py (second pre-submission review; not part of the protocol).
TRF   fixed-frequency trigonometric layer against Q, Q0, TR and D in all six settings.
LIN   linear output head on deterministic data: contrasts and the extrapolation error per compartment.
PRED  noisy-data runs scored against the deterministic trajectory and against the mean of the five noisy paths.
LR    learning rate chosen per model and split by the mean validation error over seeds (1e-3, 3e-3, 1e-2).
Crossed bootstrap over paths and seeds with B = 10,000 and Holm correction within each family of contrasts, as in
analysis.py; difference needs the 95% interval to exclude zero and Holm p < 0.05, equivalence the 90% interval
inside +-0.01. Random numbers from SeedSequence(2029)."""
import glob
import json
import os

import numpy as np
import pandas as pd

import analysis as A
import experiment as E

rng = np.random.default_rng(np.random.SeedSequence(2029))
main = pd.concat([A.load('runs'), A.load('runs_extra')], ignore_index=True)
main = main[main.dataset.isin(['det', 's0.1', 's0.3'])]
R2 = A.load('runs_review2')
R2['lr'] = R2['lr'].astype(float)


def verdict(rs):
    for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
        r['p_holm'] = ph
        d = (r['ci_lo'] > 0 or r['ci_hi'] < 0) and ph < 0.05
        e = r['ci90_lo'] > -A.MARGIN and r['ci90_hi'] < A.MARGIN
        r['verdict'] = 'difference' if d else ('equivalent' if e else 'inconclusive')
    return rs


rows = []
# TRF
trf = pd.concat([main[main.model.isin(['Q', 'Q0', 'TR', 'D'])], R2[R2.tag == 'trf']], ignore_index=True)
for scen in ('det', 's0.1', 's0.3'):
    for kind in ('INT', 'EXT'):
        rs = [A.contrast(trf, scen, kind, a, b, rng) | dict(family='TRF') for a, b in
              (('Q', 'TRF'), ('Q0', 'TRF'), ('TRF', 'TR'), ('TRF', 'D'))]
        rows += verdict(rs)
# LIN
lin = R2[R2.tag == 'lin']
for kind in ('INT', 'EXT'):
    rs = [A.contrast(lin, 'det', kind, a, b, rng) | dict(family='LIN') for a, b in (('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0'))]
    rows += verdict(rs)
# PRED: rescoring against the deterministic trajectory and the mean of the noisy paths
Ydet = E.deterministic()
paths = {(d[0], d[1]): d[2] for d in E.DS}
prs = []
for f in glob.glob('runs_review2/pred_*.json'):
    r = json.load(open(f))
    P = np.array(r['pred_grid'])
    tr, va, te = E.split(r['kind'])
    rg = Ydet[tr].max(0) - Ydet[tr].min(0)
    mean_paths = np.mean([v for (ds, _), v in paths.items() if ds == r['dataset']], 0)
    prs.append(dict(dataset=r['dataset'], path=r['path'], kind=r['kind'], model=r['model'], seed=r['seed'],
                    test_macro_nrmse=float(np.mean(np.sqrt(np.mean((P[te] - Ydet[te]) ** 2, 0)) / rg)),
                    nrmse_vs_pathmean=float(np.mean(np.sqrt(np.mean((P[te] - mean_paths[te]) ** 2, 0)) / rg)),
                    nrmse_vs_own_path=r['test_macro_nrmse']))
PR = pd.DataFrame(prs)
for scen in ('s0.1', 's0.3'):
    for kind in ('INT', 'EXT'):
        for target, col in (('deterministic', 'test_macro_nrmse'), ('path mean', 'nrmse_vs_pathmean')):
            d = PR.copy(); d['test_macro_nrmse'] = PR[col]
            rs = [A.contrast(d, scen, kind, a, b, rng) | dict(family=f'PRED vs {target}') for a, b in
                  (('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0'))]
            rows += verdict(rs)
            rows += [A.contrast(d, scen, kind, 'L', 'D', rng) | dict(family=f'PRED vs {target}, L', p_holm=np.nan, verdict='descriptive')]
# LR: main deterministic runs at 3e-3 plus the two other rates
lrd = pd.concat([main[(main.dataset == 'det') & main.model.isin(['Q', 'Q0', 'TR', 'D'])].assign(lr=3e-3), R2[R2.tag == 'lr']], ignore_index=True)
sel = lrd.groupby(['kind', 'model', 'lr']).best_val.mean().reset_index()
pick = sel.loc[sel.groupby(['kind', 'model']).best_val.idxmin()][['kind', 'model', 'lr']]
chosen = lrd.merge(pick, on=['kind', 'model', 'lr'])
for kind in ('INT', 'EXT'):
    rs = [A.contrast(chosen, 'det', kind, a, b, rng) | dict(family='LR selected') for a, b in (('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0'))]
    rows += verdict(rs)
C = pd.DataFrame(rows)
C.to_csv('results_review2_runs_contrasts.csv', index=False)
lv = pd.concat([trf.assign(set='TRF'), lin.assign(set='LIN'), PR.assign(set='PRED vs deterministic'),
                PR.assign(test_macro_nrmse=PR.nrmse_vs_pathmean, set='PRED vs path mean'),
                PR.assign(test_macro_nrmse=PR.nrmse_vs_own_path, set='PRED vs own path'),
                chosen.assign(set='LR selected')], ignore_index=True)
L = lv.groupby(['set', 'dataset', 'kind', 'model']).agg(runs=('seed', 'size'), nrmse=('test_macro_nrmse', 'mean')).reset_index()
L.to_csv('results_review2_runs_levels.csv', index=False)
pick.to_csv('results_review2_lr_selected.csv', index=False)
sigm = main[(main.dataset == 'det') & main.model.isin(['Q', 'Q0', 'TR', 'D'])]
comp = pd.concat([lin.assign(head='linear'), sigm.assign(head='sigmoid')]).query("kind == 'EXT'").groupby(['head', 'model'])[[f'test_nrmse_{n}' for n in 'XBCRE']].mean()
comp.to_csv('results_review2_lin_compartments.csv')
pd.set_option('display.width', 250)
print(pick.to_string(index=False)); print(comp.round(3))
print(L[L.set != 'TRF'].round(4).to_string(index=False))
print(C[['family', 'scenario', 'split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'verdict']].round(4).to_string(index=False))
