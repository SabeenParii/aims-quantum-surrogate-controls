"""Post hoc check 3 of posthoc_r7_plan.txt: Q - TRW on the forced model (Holm over the two splits), TRW - TR descriptive.
Writes results_r7_trw.csv."""
import numpy as np
import pandas as pd
import analysis as A

O = pd.concat([A.load('runs_osc'), A.load('runs_trw')], ignore_index=True)
assert (O.model == 'TRW').sum() == 20 and O.finite.all()
rows = []
for kind, sq in zip(('INT', 'EXT'), np.random.SeedSequence(20261208).spawn(2)):
    rng = np.random.default_rng(sq)
    rows.append(A.contrast(O, 'osc', kind, 'Q', 'TRW', rng))
    r = A.contrast(O, 'osc', kind, 'TRW', 'TR', rng); r['descriptive'] = True; rows.append(r)
T = pd.DataFrame(rows); T['descriptive'] = T.descriptive.fillna(False).astype(bool)
m = ~T.descriptive
T.loc[m, 'p_holm'] = A.holm(T.loc[m, 'p'].tolist())
T['interval_alone'] = np.where(T.ci_lo > 0, 'higher', np.where(T.ci_hi < 0, 'lower', 'inconclusive'))
T['holm_verdict'] = np.where(m & (T.p_holm < 0.05), np.where(T['diff'] > 0, 'higher', 'lower'), np.where(m, 'inconclusive', ''))
lv = O[O.dataset == 'osc'].groupby(['kind', 'model']).test_macro_nrmse.mean().unstack()
T.to_csv('results_r7_trw.csv', index=False)
pd.set_option('display.width', 200)
print(T[['split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p', 'p_holm', 'interval_alone', 'holm_verdict']].round(4).to_string(index=False)); print(lv.round(4))
