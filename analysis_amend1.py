"""Amendment 1 analysis: QF - TR, QF - D, QF - QF0 (Holm over the three), and QF - Q (descriptive)."""
import os
import numpy as np
import pandas as pd
import analysis as A


def run(out='results_amend1'):
    os.makedirs(out, exist_ok=True)
    df = A.load('runs')
    rng = np.random.default_rng(np.random.SeedSequence(20261201))
    rows = []
    for scen in ('det', 's0.1', 's0.3'):
        for kind in ('INT', 'EXT'):
            rs = [A.contrast(df, scen, kind, a, b, rng) for a, b in (('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0'))]
            for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
                r['p_holm'] = ph
            d = A.contrast(df, scen, kind, 'QF', 'Q', rng)
            d['p_holm'] = np.nan
            for r in rs + [d]:
                dv = 'difference' if (r['ci_lo'] > 0 or r['ci_hi'] < 0) else ''
                eq = 'equivalent' if (r['ci90_lo'] > -A.MARGIN and r['ci90_hi'] < A.MARGIN) else ''
                r['verdict'] = ', '.join(x for x in (dv, eq) if x) or 'inconclusive'
            d['verdict'] += ' (descriptive)'
            rows += rs + [d]
    C = pd.DataFrame(rows)
    C.to_csv(f'{out}/contrasts.csv', index=False)
    lv = (df[df.model.isin(['QF', 'QF0'])].groupby(['dataset', 'kind', 'model'])
          .agg(runs=('seed', 'size'), test_nrmse=('test_macro_nrmse', 'mean'), test_nrmse_sd=('test_macro_nrmse', 'std'),
               train_nrmse=('train_macro_nrmse', 'mean'), seconds=('seconds', 'mean'),
               failed=('finite', lambda x: int((~x).sum()))).reset_index())
    lv.to_csv(f'{out}/levels.csv', index=False)
    best = (df.loc[df.groupby(['dataset', 'path', 'kind', 'seed']).test_macro_nrmse.idxmin()]
            .groupby(['dataset', 'kind', 'model']).size().unstack(fill_value=0))
    best.to_csv(f'{out}/best_counts_all6.csv')
    return C, lv, best


if __name__ == '__main__':
    C, lv, best = run()
    pd.set_option('display.width', 200)
    print(lv.round(4).to_string(index=False)); print(C.round(4).to_string(index=False)); print(best)
