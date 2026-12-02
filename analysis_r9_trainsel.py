"""Check 3 of posthoc_r9_plan.txt: contrasts of the positive control with selection by training loss."""
import numpy as np
import pandas as pd
import analysis as A

O = A.load('runs_trainsel'); assert len(O) == 100 and O.finite.all()
rows = []
for kind, sq in zip(('INT', 'EXT'), np.random.SeedSequence(20261210).spawn(2)):
    rng = np.random.default_rng(sq); fam = []
    for b in ('D', 'Q0', 'TR', 'TRW'):
        fam.append(A.contrast(O, 'osc', kind, 'Q', b, rng))
    ph = A.holm([r['p'] for r in fam])
    for r, p in zip(fam, ph):
        r['p_holm'] = p; rows.append(r)
T = pd.DataFrame(rows)
T['interval_verdict'] = np.where(T.ci_lo > 0, 'higher', np.where(T.ci_hi < 0, 'lower', 'inconclusive'))
T['holm_verdict'] = np.where(T.p_holm < 0.05, np.where(T['diff'] > 0, 'higher', 'lower'), 'inconclusive')
lv = O.groupby(['kind', 'model']).agg(test=('test_macro_nrmse', 'mean'), train_r2=('train_macro_r2', 'mean'), best_epoch=('best_epoch', 'median')).reset_index()
T.to_csv('results_r9_trainsel.csv', index=False); lv.to_csv('results_r9_trainsel_levels.csv', index=False)
pd.set_option('display.width', 200); print(T[['split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'interval_verdict', 'holm_verdict']].round(4).to_string(index=False)); print(lv.round(4))
