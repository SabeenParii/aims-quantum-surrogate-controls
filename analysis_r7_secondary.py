"""Secondary outcomes of the protocol (training NRMSE, per-compartment test NRMSE) for the main and amendment runs, and a
descriptive relative equivalence margin (90% interval within +-10% of the mean test NRMSE of the comparator).
Writes results_r7_secondary.csv and results_r7_relmargin.csv. Post hoc, descriptive."""
import pandas as pd
import analysis as A

R = pd.concat([A.load('runs'), A.load('runs_amend1') if __import__('os').path.isdir('runs_amend1') else pd.DataFrame()], ignore_index=True)
for c, k in enumerate('XBCRE'):
    if f'test_nrmse_{k}' not in R:
        R[f'test_nrmse_{k}'] = R.test_nrmse.map(lambda v: v[c])
cols = ['train_macro_nrmse', 'test_macro_nrmse'] + [f'test_nrmse_{k}' for k in 'XBCRE']
S = R.groupby(['dataset', 'kind', 'model'])[cols].mean().reset_index()
S['dataset'] = S.dataset.map(lambda d: 'det' if d == 'det' else d.split('_')[0])
S = S.groupby(['dataset', 'kind', 'model'])[cols].mean().reset_index()
S.to_csv('results_r7_secondary.csv', index=False)
I = pd.read_csv('results_review6_inference.csv')
lev = {(r.dataset, r.kind, r.model): r.test_macro_nrmse for r in S.itertuples()}
L20 = pd.read_csv('results_paths20_levels.csv')
lev20 = {(r.dataset, r.kind, r.model): r.test_nrmse for r in L20.itertuples()}
rows = []
for r in I.itertuples():
    ref = r.contrast.split(' - ')[1]
    m = (lev20 if r.paths == 20 else lev).get((r.scenario, r.split, ref))
    rows.append(dict(family=r.family, paths=r.paths, scenario=r.scenario, split=r.split, contrast=r.contrast, diff=r.diff,
                     ci90_lo=r.ci90_lo, ci90_hi=r.ci90_hi, comparator_error=m, margin=0.1 * m,
                     equivalent_rel=bool(m is not None and r.ci90_lo > -0.1 * m and r.ci90_hi < 0.1 * m)))
T = pd.DataFrame(rows); T.to_csv('results_r7_relmargin.csv', index=False)
print(S.round(4).to_string(index=False))
print(T.groupby(['paths', T.scenario != 'det']).equivalent_rel.agg(['sum', 'size']))
print(T[T.equivalent_rel][['paths', 'scenario', 'split', 'contrast', 'diff', 'ci90_lo', 'ci90_hi', 'margin']].round(4).to_string(index=False))
