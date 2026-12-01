"""Post hoc checks (not in the protocol): linear feature layer L in all six settings, and the main models on deterministic
data from a second initial state. Same bootstrap and Holm correction as analysis.py; random numbers from SeedSequence(2027)."""
import numpy as np, pandas as pd
import analysis as A
df = pd.concat([A.load('runs'), A.load('runs_extra')], ignore_index=True)
rng = np.random.default_rng(np.random.SeedSequence(2027))
rows = []
for scen in ('det', 's0.1', 's0.3', 'detalt'):
    for kind in ('INT', 'EXT'):
        pairs = [('L', 'D'), ('L', 'TR')] if scen != 'detalt' else [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0'), ('L', 'D')]
        rs = [A.contrast(df, scen, kind, a, b, rng) for a, b in pairs]
        for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
            r['p_holm'] = ph
            d = (r['ci_lo'] > 0 or r['ci_hi'] < 0) and ph < 0.05
            e = r['ci90_lo'] > -A.MARGIN and r['ci90_hi'] < A.MARGIN
            r['verdict'] = 'difference' if d else ('equivalent' if e else 'inconclusive')
        rows += rs
C = pd.DataFrame(rows); C.to_csv('results_extra_contrasts.csv', index=False)
lv = df.groupby(['dataset', 'kind', 'model']).agg(runs=('seed', 'size'), nrmse=('test_macro_nrmse', 'mean'), sd=('test_macro_nrmse', 'std')).reset_index()
lv.to_csv('results_extra_levels.csv', index=False)
pd.set_option('display.width', 200)
print(lv[lv.model.isin(['L', 'D', 'TR', 'Q', 'Q0']) & (lv.dataset.isin(['detalt']) | (lv.model == 'L') | (lv.model == 'D'))].round(4).to_string(index=False))
print(C[['scenario', 'split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'verdict']].round(4).to_string(index=False))
best = df[df.dataset == 'detalt'].loc[lambda x: x.groupby(['kind', 'seed']).test_macro_nrmse.idxmin()].groupby(['kind', 'model']).size()
print(best)
