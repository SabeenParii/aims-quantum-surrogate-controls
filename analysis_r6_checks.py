"""Analysis of the two post hoc checks of the sixth review, as fixed in posthoc_oscillation_plan.txt and
posthoc_longtrain_plan.txt before their runs. p values by inverting the percentile interval (analysis_review6.py).
Writes results_osc_contrasts.csv, results_osc_levels.csv, results_long_contrasts.csv, results_long_levels.csv,
results_long_diagnostics.csv."""
import numpy as np
import pandas as pd
import analysis as A

INV = {}
_o = A.boot_p


def bp(d, e):
    B = len(d)
    INV['p'] = float(min(1, 2 * min((np.sum(d <= 0) + 1) / (B + 1), (np.sum(d >= 0) + 1) / (B + 1))))
    return _o(d, e)


A.boot_p = bp


def family(df, scen, kind, pairs, rng):
    rs = []
    for a, b in pairs:
        r = A.contrast(df, scen, kind, a, b, rng); r['p_inv'] = INV['p']; rs.append(r)
    for r, h, hc in zip(rs, A.holm([r['p_inv'] for r in rs]), A.holm([r['p'] for r in rs])):
        exc = r['ci_lo'] > 0 or r['ci_hi'] < 0
        sgn = 'higher' if r['diff'] > 0 else 'lower'
        r.update(p_inv_holm=h, p_holm_centred=hc, protocol_rule=sgn if exc else 'inconclusive',
                 holm_inverted=sgn if h < 0.05 else 'inconclusive',
                 conjunctive=sgn if (exc and hc < 0.05) else 'inconclusive',
                 equivalent=bool(r['ci90_lo'] > -A.MARGIN and r['ci90_hi'] < A.MARGIN))
    return rs


def levels(df):
    return (df.groupby(['kind', 'model']).agg(runs=('seed', 'size'), test_nrmse=('test_macro_nrmse', 'mean'),
            test_sd=('test_macro_nrmse', 'std'), train_nrmse=('train_macro_nrmse', 'mean'), train_r2=('train_macro_r2', 'mean'),
            at_cap=('epochs', lambda x: float(np.mean(x >= x.max()))), best_epoch=('best_epoch', 'median'),
            epochs=('epochs', 'median'), seconds=('seconds', 'mean')).reset_index())


# positive control
O = A.load('runs_osc')
assert len(O) == 80 and O.finite.all()
rows = []
for kind, sq in zip(('INT', 'EXT'), np.random.SeedSequence(20261205).spawn(2)):
    rows += family(O, 'osc', kind, [('Q', 'D'), ('Q', 'Q0'), ('Q', 'TR')], np.random.default_rng(sq))
pd.DataFrame(rows).to_csv('results_osc_contrasts.csv', index=False)
lo = levels(O); lo.to_csv('results_osc_levels.csv', index=False)
# longer training
L = A.load('runs_long')
assert len(L) == 80 and L.finite.all()
rows = []
for kind, sq in zip(('INT', 'EXT'), np.random.SeedSequence(20261206).spawn(2)):
    rows += family(L, 'det', kind, [('Q', 'D'), ('Q', 'TR'), ('QF', 'D'), ('QF', 'TR')], np.random.default_rng(sq))
pd.DataFrame(rows).to_csv('results_long_contrasts.csv', index=False)
ll = levels(L)
ll['at_cap'] = L.groupby(['kind', 'model']).epochs.apply(lambda x: float(np.mean(x >= 20000))).values
base = A.load('runs')
base = base[base.dataset == 'det']
b = base.groupby(['kind', 'model']).agg(test5000=('test_macro_nrmse', 'mean'), at_cap5000=('epochs', lambda x: float(np.mean(x >= 5000))),
                                       train_r2_5000=('train_macro_r2', 'mean')).reset_index()
ll = ll.merge(b, on=['kind', 'model'], how='left'); ll['change'] = ll.test_nrmse - ll.test5000
ll.to_csv('results_long_levels.csv', index=False)
pd.set_option('display.width', 250)
print(lo.round(4).to_string(index=False)); print(pd.read_csv('results_osc_contrasts.csv')[['split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_inv_holm', 'protocol_rule', 'holm_inverted', 'conjunctive']].round(4).to_string(index=False))
print(ll.round(4).to_string(index=False)); print(pd.read_csv('results_long_contrasts.csv')[['split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_inv_holm', 'protocol_rule', 'holm_inverted', 'conjunctive']].round(4).to_string(index=False))
