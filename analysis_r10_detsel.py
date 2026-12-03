"""Check 1 of posthoc_r10_plan.txt: contrasts of the deterministic runs with selection by training loss.
Writes results_r10_detsel.csv and results_r10_detsel_levels.csv."""
import numpy as np
import pandas as pd
import analysis as A

O = A.load('runs_detsel'); assert len(O) == 80 and O.finite.all(), len(O)
M = A.load('runs'); M = M[M.dataset == 'det']
rows = []
for kind, sq in zip(('INT', 'EXT'), np.random.SeedSequence(20261211).spawn(2)):
    rng = np.random.default_rng(sq); fam = []
    for b in ('D', 'TR', 'Q0'):
        fam.append(A.contrast(O, 'det', kind, 'Q', b, rng))
    ph = A.holm([r['p'] for r in fam])
    for r, p in zip(fam, ph):
        r['p_holm'] = p; rows.append(r)
T = pd.DataFrame(rows)
T['interval_verdict'] = np.where(T.ci_lo > 0, 'higher', np.where(T.ci_hi < 0, 'lower', 'inconclusive'))
T['holm_verdict'] = np.where(T.p_holm < 0.05, np.where(T['diff'] > 0, 'higher', 'lower'), 'inconclusive')
lv = O.groupby(['kind', 'model']).agg(test=('test_macro_nrmse', 'mean'), train_r2=('train_macro_r2', 'mean'),
                                      best_epoch=('best_epoch', 'median'), at_cap=('epochs', lambda e: int((e >= 5000).sum()))).reset_index()
lv['test_val'] = [M[(M.kind == k) & (M.model == m)].test_macro_nrmse.mean() for k, m in zip(lv.kind, lv.model)]
T.to_csv('results_r10_detsel.csv', index=False); lv.to_csv('results_r10_detsel_levels.csv', index=False)
pd.set_option('display.width', 200)
print(T[['split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'interval_verdict', 'holm_verdict']].round(4).to_string(index=False))
print(lv.round(4).to_string(index=False))
