"""Post hoc statistics requested in the second pre-submission review (no new runs).
1. For every prespecified contrast (main runs and amendment): unadjusted p, and simultaneous (Bonferroni) percentile intervals at
   1 - 0.05/3, which cover the three contrasts of a family together, from the same crossed bootstrap.
2. A random-effects sensitivity analysis: the paired differences (paths x seeds) are decomposed by a two-way ANOVA into path, seed
   and residual variance; the standard error of the mean is sqrt(s_p^2/P + s_s^2/S + s_e^2/(PS)) and the 95% interval uses a t
   quantile with min(P, S) - 1 degrees of freedom (for deterministic data, the seeds only).
3. Descriptive Q0 - D contrasts, and per-compartment test NRMSE on the extrapolation split with the floor set by the output ceiling.
Random numbers from SeedSequence(2028)."""
import numpy as np
import pandas as pd
from scipy import stats

import analysis as A
import experiment as E

B = 10000
rng = np.random.default_rng(np.random.SeedSequence(2028))
df = pd.concat([A.load('runs'), A.load('results_amend1/../runs')], ignore_index=True).drop_duplicates(
    subset=['dataset', 'path', 'kind', 'model', 'seed'])
FAM = {'main': [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')], 'amend': [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')],
       'descriptive': [('Q0', 'D'), ('QF0', 'D')]}


def diffs(scen, kind, a, b):
    d = df[(df.dataset == scen) & (df.kind == kind)]
    pa = d[d.model == a].set_index(['path', 'seed']).test_macro_nrmse
    pb = d[d.model == b].set_index(['path', 'seed']).test_macro_nrmse
    j = pa.index.intersection(pb.index)
    return (pa.loc[j] - pb.loc[j]).unstack('seed').values


def boot(M):
    P, S = M.shape
    out = np.empty(B)
    for i in range(B):
        pi = rng.integers(0, P, P) if P > 1 else np.zeros(1, int)
        out[i] = M[np.ix_(pi, rng.integers(0, S, S))].mean()
    return out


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


rows = []
for scen in ('det', 's0.1', 's0.3'):
    for kind in ('INT', 'EXT'):
        for fam, pairs in FAM.items():
            fr = []
            for a, b in pairs:
                M = diffs(scen, kind, a, b)
                if M.size == 0:
                    continue
                d = boot(M); est = M.mean()
                c = d - d.mean()
                p = float(max((np.sum(np.abs(c) >= abs(est)) + 1) / (B + 1), 1 / (B + 1)))
                lo, hi = np.percentile(d, [2.5, 97.5]); slo, shi = np.percentile(d, [100 * 0.05 / 6, 100 * (1 - 0.05 / 6)])
                rlo, rhi, rp = re_interval(M)
                fr.append(dict(scenario=scen, split=kind, family=fam, contrast=f'{a} - {b}', diff=est, ci_lo=lo, ci_hi=hi,
                               sim_lo=slo, sim_hi=shi, p_unadj=p, re_lo=rlo, re_hi=rhi, re_p=rp))
            if fam != 'descriptive' and fr:
                for r, q in zip(fr, A.holm([r['p_unadj'] for r in fr])):
                    r['p_holm'] = q
                for r, q in zip(fr, A.holm([r['re_p'] for r in fr])):
                    r['re_p_holm'] = q
            rows += fr
C = pd.DataFrame(rows)
C['sim_excludes_zero'] = (C.sim_lo > 0) | (C.sim_hi < 0)
C['re_difference'] = ((C.re_lo > 0) | (C.re_hi < 0)) & (C.get('re_p_holm', 1) < 0.05)
C.to_csv('results_review2_stats.csv', index=False)
pd.set_option('display.width', 250)
print(C.round(4).to_string(index=False))

# per-compartment extrapolation error and the floor set by the output ceiling
tr, va, te = E.split('EXT')
Y = E.deterministic()
mn, rg = Y[tr].min(0), Y[tr].max(0) - Y[tr].min(0)
z = 0.05 + 0.9 * (Y[te] - mn) / rg
floor = np.sqrt(np.mean((np.clip(z, 0, 1) - z) ** 2, 0)) / 0.9
pc = df[(df.dataset == 'det') & (df.kind == 'EXT')].groupby('model')[[f'test_nrmse_{n}' for n in 'XBCRE']].mean()
pc.loc['floor'] = floor
pc['macro'] = pc.mean(1)
pc.to_csv('results_review2_ext_compartments.csv')
print(pc.round(4))
