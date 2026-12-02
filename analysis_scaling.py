"""Post hoc check of trainable input scaling (posthoc_scaling_plan.txt, written before its runs).
QS (runs_scaling/) against D, TR and Q (runs/), deterministic data, splits INT and EXT, ten seeds each.
One Holm family of three contrasts per split, crossed bootstrap with 10,000 replicates as in analysis.py,
SeedSequence(20261203), one generator per split in the order INT, EXT. Verdicts under the rule of the article
(95% interval excludes zero and Holm p < 0.05) and the literal protocol rule (95% interval excludes zero);
equivalence if the 90% interval lies within +-0.01. Writes results_scaling_contrasts.csv and results_scaling_levels.csv."""
import numpy as np
import pandas as pd

import analysis as A

old = A.load('runs'); new = A.load('runs_scaling')
df = pd.concat([old[old.dataset == 'det'], new], ignore_index=True)
assert not df.duplicated(['dataset', 'path', 'kind', 'model', 'seed']).any()
assert df.finite.all()
cnt = df[df.model.isin(['QS', 'D', 'TR', 'Q'])].groupby(['kind', 'model']).size()
assert (cnt == 10).all() and len(cnt) == 8, cnt
rows = []
for kind, sq in zip(('INT', 'EXT'), np.random.SeedSequence(20261203).spawn(2)):
    rng = np.random.default_rng(sq)
    rs = [A.contrast(df, 'det', kind, 'QS', b, rng) for b in ('D', 'TR', 'Q')]
    for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
        r['p_holm'] = ph
        ci = r['ci_lo'] > 0 or r['ci_hi'] < 0
        sgn = 'higher' if r['diff'] > 0 else 'lower'
        r['article_rule'] = sgn if (ci and ph < 0.05) else 'inconclusive'
        r['protocol_rule'] = sgn if ci else 'inconclusive'
        r['equivalent'] = bool(r['ci90_lo'] > -A.MARGIN and r['ci90_hi'] < A.MARGIN)
    rows += rs
C = pd.DataFrame(rows)
C.to_csv('results_scaling_contrasts.csv', index=False)
lv = (df[df.model.isin(['QS', 'D', 'TR', 'Q'])].groupby(['kind', 'model'])
      .agg(runs=('seed', 'size'), test_nrmse=('test_macro_nrmse', 'mean'), test_nrmse_sd=('test_macro_nrmse', 'std'))
      .reset_index())
lv.to_csv('results_scaling_levels.csv', index=False)
pd.set_option('display.width', 250)
print(lv.round(4).to_string(index=False))
print(C[['split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'ci90_lo', 'ci90_hi', 'p_holm', 'article_rule', 'protocol_rule',
         'equivalent']].round(4).to_string(index=False))

# Descriptive: learned input scales (last 15 feature parameters of each run)
import glob
import json
W = np.array([json.load(open(f))['feature_params'][45:] for f in sorted(glob.glob('runs_scaling/*.json'))])
sc = dict(runs=len(W), min=float(W.min()), p5=float(np.percentile(W, 5)), median=float(np.median(W)),
          p95=float(np.percentile(W, 95)), max=float(W.max()), mean_abs_change=float(np.abs(W - 1).mean()))
json.dump(sc, open('results_scaling_scales.json', 'w'), indent=1)
print(sc)
