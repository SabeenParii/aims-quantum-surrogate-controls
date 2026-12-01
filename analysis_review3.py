"""Post hoc statistics requested in the third pre-submission review (no new runs).
1. Exact paired sign-flip permutation test over the 10 seeds for every deterministic contrast of the protocol and the
   amendment (2^10 = 1,024 sign patterns, two-sided), with Holm correction within each setting.
2. Difference detectable with 80% power at the 5% level, 2.8 bootstrap standard errors, for every contrast.
Writes results_review3_signflip.csv and results_review3_detectable.csv."""
import itertools
import numpy as np
import pandas as pd
import analysis as A

df = pd.concat([A.load('runs'), A.load('results_amend1/../runs')], ignore_index=True).drop_duplicates(
    subset=['dataset', 'path', 'kind', 'model', 'seed'])
FAM = {'main': [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')], 'amend': [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')]}
signs = np.array(list(itertools.product([1, -1], repeat=10)))
rows = []
for kind in ('INT', 'EXT'):
    for fam, pairs in FAM.items():
        fr = []
        for a, b in pairs:
            d = df[(df.dataset == 'det') & (df.kind == kind)]
            pa = d[d.model == a].set_index('seed').test_macro_nrmse; pb = d[d.model == b].set_index('seed').test_macro_nrmse
            x = (pa - pb.loc[pa.index]).values
            obs = abs(x.mean()); null = np.abs((signs * x).mean(1))
            p = float(np.mean(null >= obs - 1e-15))
            fr.append(dict(split=kind, family=fam, contrast=f'{a} - {b}', diff=x.mean(), p_signflip=p))
        for r, q in zip(fr, A.holm([r['p_signflip'] for r in fr])):
            r['p_signflip_holm'] = q
        rows += fr
P = pd.DataFrame(rows)
C = pd.concat([pd.read_csv('results/contrasts.csv').assign(family='main'), pd.read_csv('results_amend1/contrasts.csv').assign(family='amend')])
det = C[C.scenario == 'det'][['split', 'contrast', 'ci_lo', 'ci_hi', 'p_holm', 'verdict']]
P = P.merge(det, on=['split', 'contrast'], how='left')

P.to_csv('results_review3_signflip.csv', index=False)
C['se'] = (C.ci_hi - C.ci_lo) / 3.92
C['detectable_80'] = 2.8 * C.se
C[['scenario', 'split', 'family', 'contrast', 'diff', 'se', 'detectable_80']].to_csv('results_review3_detectable.csv', index=False)
pd.set_option('display.width', 250)
print(P.round(4).to_string(index=False))
print(C.groupby('scenario').detectable_80.agg(['min', 'max']).round(3))
