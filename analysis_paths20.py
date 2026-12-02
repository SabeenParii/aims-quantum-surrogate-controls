"""Post hoc extension to 20 sample paths per noise level (posthoc_paths20_plan.txt, written before its runs).

The 15 new paths per noise level (runs_paths20/) are pooled with the five prespecified paths (runs/), giving
20 paths x 5 model seeds per model, noise level and split. Contrasts Q-TR, Q-D, Q-Q0 (family main) and QF-TR, QF-D,
QF-QF0 (family amend), one Holm family per setting, crossed bootstrap over paths and seeds with 10,000 replicates,
in macro test NRMSE. Decision rule of Section 4.4 of the protocol: difference if the 95% interval excludes zero and
the Holm p value is below 0.05; equivalent if the 90% interval lies within +-0.01; otherwise inconclusive.
Also reported: the difference detectable with 80% power, 2.8 bootstrap standard errors.
Random numbers: SeedSequence(20261202), one generator per setting in the order s0.1 INT, s0.1 EXT, s0.3 INT, s0.3 EXT.
Writes results_paths20_contrasts.csv and results_paths20_levels.csv."""
import numpy as np
import pandas as pd

import analysis as A

FAM = {'main': [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')], 'amend': [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')]}
old = A.load('runs')
new = A.load('runs_paths20')
df = pd.concat([old[old.dataset != 'det'], new], ignore_index=True)
assert not df.duplicated(['dataset', 'path', 'kind', 'model', 'seed']).any()
assert df.finite.all()
cnt = df.groupby(['dataset', 'kind', 'model']).size()
assert (cnt == 100).all(), cnt[cnt != 100]

rows = []
settings = [(s, k) for s in ('s0.1', 's0.3') for k in ('INT', 'EXT')]
for (scen, kind), sq in zip(settings, np.random.SeedSequence(20261202).spawn(len(settings))):
    rng = np.random.default_rng(sq)
    for fam, pairs in FAM.items():
        rs = [A.contrast(df, scen, kind, a, b, rng) | {'family': fam} for a, b in pairs]
        for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
            r['p_holm'] = ph
            r['se'] = (r['ci_hi'] - r['ci_lo']) / 3.92
            r['detectable_80'] = 2.8 * r['se']
            dif = (r['ci_lo'] > 0 or r['ci_hi'] < 0) and ph < 0.05
            eq = r['ci90_lo'] > -A.MARGIN and r['ci90_hi'] < A.MARGIN
            r['verdict'] = ', '.join(x for x in (('difference' if dif else ''), ('equivalent' if eq else '')) if x) or 'inconclusive'
        rows += rs
C = pd.DataFrame(rows)
assert (C.n_paths == 20).all() and (C.n_seeds == 5).all()
C.to_csv('results_paths20_contrasts.csv', index=False)
lv = (df.groupby(['dataset', 'kind', 'model'])
      .agg(runs=('seed', 'size'), paths=('path', 'nunique'), test_nrmse=('test_macro_nrmse', 'mean'),
           test_nrmse_sd=('test_macro_nrmse', 'std'), test_r2=('test_macro_r2', 'mean')).reset_index())
lv.to_csv('results_paths20_levels.csv', index=False)
pd.set_option('display.width', 250)
print(lv.round(4).to_string(index=False))
print(C[['scenario', 'split', 'family', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'detectable_80',
         'verdict']].round(4).to_string(index=False))
