"""Adds verdict_holm: 'difference' needs the 95% CI to exclude zero AND Holm p < 0.05 (the original verdict column
used the unadjusted CI only). Original columns are kept unchanged."""
import pandas as pd
for f in ('results/contrasts.csv', 'results_amend1/contrasts.csv'):
    d = pd.read_csv(f)
    def v(r):
        dif = (r.ci_lo > 0 or r.ci_hi < 0) and (pd.isna(r.p_holm) or r.p_holm < 0.05)
        eq = r.ci90_lo > -0.01 and r.ci90_hi < 0.01
        out = ', '.join(x for x in ('difference' if dif else '', 'equivalent' if eq else '') if x) or 'inconclusive'
        return out + (' (descriptive)' if pd.isna(r.p_holm) else '')
    d['verdict_holm'] = d.apply(v, axis=1); d.to_csv(f, index=False)
    print(f, (d.verdict.str.split(' ').str[0] != d.verdict_holm.str.split(' ').str[0]).sum(), 'changed')
