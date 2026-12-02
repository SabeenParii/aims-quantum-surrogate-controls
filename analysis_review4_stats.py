"""Post hoc sensitivity statistics computed from the SAME bootstrap replicates as the prespecified analysis.
The replicates of analysis.py (seed 2026) and analysis_amend1.py (seed 20261201) are regenerated in the same order,
so every difference, interval and p-value matches results/contrasts.csv and results_amend1/contrasts.csv exactly.
The two descriptive contrasts (Q0-D, QF0-D) use their own generator (seed 2028).
Writes results_review4_stats.csv and results_bootstrap_draws.npz (all replicates)."""
import numpy as np
import pandas as pd
from scipy import stats
import analysis as A

B = A.B
df = A.load('runs')


def draws(scen, kind, a, b, rng):
    d = df[(df.dataset == scen) & (df.kind == kind)]
    pa = d[d.model == a].set_index(['path', 'seed']).test_macro_nrmse
    pb = d[d.model == b].set_index(['path', 'seed']).test_macro_nrmse
    j = pa.index.intersection(pb.index)
    M = (pa.loc[j] - pb.loc[j]).unstack('seed').values
    P, S = M.shape
    out = np.empty(B)
    for i in range(B):  # identical call order to analysis.contrast
        pi = rng.integers(0, P, P) if P > 1 else np.zeros(1, int)
        si = rng.integers(0, S, S)
        out[i] = np.nanmean(M[np.ix_(pi, si)])
    return M, out


def re_interval(M):
    P, S = M.shape
    m = M.mean()
    if P == 1:
        se = M.std(ddof=1) / np.sqrt(S); dfree = S - 1
    else:
        rm, cm = M.mean(1), M.mean(0)
        msp = S * np.sum((rm - m) ** 2) / (P - 1)
        mss = P * np.sum((cm - m) ** 2) / (S - 1)
        res = M - rm[:, None] - cm[None, :] + m
        mse = np.sum(res ** 2) / ((P - 1) * (S - 1))
        sp2, ss2 = max((msp - mse) / S, 0), max((mss - mse) / P, 0)
        se = np.sqrt(sp2 / P + ss2 / S + mse / (P * S)); dfree = min(P, S) - 1
    q = stats.t.ppf(0.975, dfree)
    return m - q * se, m + q * se, 2 * stats.t.sf(abs(m / se), dfree)


def summarise(scen, kind, fam, a, b, M, d):
    est = float(np.nanmean(M)); p = A.boot_p(d, est)
    lo, hi = np.percentile(d, [2.5, 97.5]); slo, shi = np.percentile(d, [100 * 0.05 / 6, 100 * (1 - 0.05 / 6)])
    rlo, rhi, rp = re_interval(M)
    return dict(scenario=scen, split=kind, family=fam, contrast=f'{a} - {b}', diff=est, ci_lo=lo, ci_hi=hi, sim_lo=slo,
                sim_hi=shi, p_unadj=p, mc_se=np.sqrt(p * (1 - p) / B), se=d.std(ddof=1), re_lo=rlo, re_hi=rhi, re_p=rp)


rows, store = [], {}
r_main = np.random.default_rng(np.random.SeedSequence(2026))
r_amend = np.random.default_rng(np.random.SeedSequence(20261201))
r_desc = np.random.default_rng(np.random.SeedSequence(2028))
for scen in ('det', 's0.1', 's0.3'):
    for kind in ('INT', 'EXT'):
        for fam, pairs, rng in (('main', [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')], r_main),
                                ('amend', [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0'), ('QF', 'Q')], r_amend),
                                ('descriptive', [('Q0', 'D'), ('QF0', 'D')], r_desc)):
            fr = []
            for a, b in pairs:
                M, d = draws(scen, kind, a, b, rng)
                store[f'{scen}|{kind}|{a}-{b}'] = d
                r = summarise(scen, kind, fam, a, b, M, d)
                if (a, b) == ('QF', 'Q'):
                    r['family'] = 'descriptive'
                fr.append(r)
            tested = [r for r in fr if r['family'] != 'descriptive']
            for r, q in zip(tested, A.holm([r['p_unadj'] for r in tested])):
                r['p_holm'] = q
            for r, q in zip(tested, A.holm([r['re_p'] for r in tested])):
                r['re_p_holm'] = q
            rows += fr
C = pd.DataFrame(rows)
C['sim_excludes_zero'] = (C.sim_lo > 0) | (C.sim_hi < 0)
C['re_difference'] = ((C.re_lo > 0) | (C.re_hi < 0)) & (C.get('re_p_holm', 1) < 0.05)
C.to_csv('results_review4_stats.csv', index=False)
np.savez_compressed('results_bootstrap_draws.npz', **store)
# consistency with the prespecified files
P0 = pd.concat([pd.read_csv('results/contrasts.csv'), pd.read_csv('results_amend1/contrasts.csv')])
m = C.merge(P0, on=['scenario', 'split', 'contrast'], suffixes=('', '_pre'))
dev = max((m.p_unadj - m.p).abs().max(), (m.ci_lo - m.ci_lo_pre).abs().max(), (m.p_holm - m.p_holm_pre).abs().max(skipna=True))
print('matched contrasts', len(m), 'max deviation from prespecified files', dev)
print('largest Monte Carlo SE of a p-value', C.mc_se.max())
