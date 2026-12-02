"""Post hoc analyses requested in the fifth pre-submission review (no new training runs).
1. Verdict of every prespecified and amendment contrast under the literal protocol rule (95% interval excludes zero)
   and under the rule of the article (95% interval excludes zero and Holm p < 0.05), with the simultaneous Bonferroni
   intervals, the random-effects analysis and, on deterministic data, the exact sign-flip test; number of verdicts that
   agree across methods. Writes results_review5_stability.csv.
2. Noisy-data contrasts scored without E (mean of X, B, C, R) and on E alone, with the 20 paths per noise level
   (crossed bootstrap, Holm within family and setting, SeedSequence(20261204)). Writes results_review5_noE.csv.
3. Test R^2 (secondary outcome of the protocol), mean over runs. Writes results_review5_testr2.csv.
4. Moments of the stochastic model: 4,000 Euler-Maruyama paths per noise level (seed 777) with the settings of the
   article; variance of log X over time, coefficient of variation and median-to-mean ratio of E(100), and the lower
   bound d E[E^2]/dt >= (sigma^2 - 2 mu_3) E[E^2]. Writes results_review5_moments.json."""
import json
import numpy as np
import pandas as pd
import analysis as A
import experiment as X

# 1. Stability of verdicts
C = pd.concat([pd.read_csv('results/contrasts.csv').assign(family='main'),
               pd.read_csv('results_amend1/contrasts.csv').assign(family='amend')], ignore_index=True)
C = C[C.p_holm.notna()].reset_index(drop=True)
S4 = pd.read_csv('results_review4_stats.csv')
SF = pd.read_csv('results_review3_signflip.csv')
rows = []
for r in C.itertuples():
    ci = r.ci_lo > 0 or r.ci_hi < 0
    sgn = 'higher' if r.diff > 0 else 'lower'
    prot = sgn if ci else 'inconclusive'
    art = sgn if (ci and r.p_holm < 0.05) else 'inconclusive'
    s = S4[(S4.scenario == r.scenario) & (S4.split == r.split) & (S4.contrast == r.contrast)].iloc[0]
    sim = sgn if s.sim_excludes_zero else 'inconclusive'
    re = sgn if s.re_difference else 'inconclusive'
    sf = np.nan
    if r.scenario == 'det':
        f = SF[(SF.split == r.split) & (SF.contrast == r.contrast)].iloc[0]
        sf = sgn if f.p_signflip_holm < 0.05 else 'inconclusive'
    vals = [prot, art, sim, re] + ([sf] if r.scenario == 'det' else [])
    rows.append(dict(scenario=r.scenario, split=r.split, family=r.family, contrast=r.contrast, diff=r.diff,
                     ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_holm=r.p_holm, protocol_rule=prot, article_rule=art,
                     bonferroni=sim, random_effects=re, signflip=sf, all_agree=len(set(vals)) == 1))
ST = pd.DataFrame(rows)
ST.to_csv('results_review5_stability.csv', index=False)

# 2. Noisy data without E and on E alone, 20 paths
old = A.load('runs'); new = A.load('runs_paths20')
df = pd.concat([old[old.dataset != 'det'], new], ignore_index=True)
df['noE'] = df[['test_nrmse_X', 'test_nrmse_B', 'test_nrmse_C', 'test_nrmse_R']].mean(1)
df['Eonly'] = df['test_nrmse_E']
FAM = {'main': [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')], 'amend': [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')]}
out = []
settings = [(sc, k, tgt) for tgt in ('noE', 'Eonly') for sc in ('s0.1', 's0.3') for k in ('INT', 'EXT')]
for (sc, k, tgt), sq in zip(settings, np.random.SeedSequence(20261204).spawn(len(settings))):
    rng = np.random.default_rng(sq)
    d = df.copy(); d['test_macro_nrmse'] = d[tgt]
    for fam, pairs in FAM.items():
        rs = [A.contrast(d, sc, k, a, b, rng) | {'family': fam, 'target': tgt} for a, b in pairs]
        for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
            r['p_holm'] = ph
            ci = r['ci_lo'] > 0 or r['ci_hi'] < 0
            sgn = 'higher' if r['diff'] > 0 else 'lower'
            r['article_rule'] = sgn if (ci and ph < 0.05) else 'inconclusive'
            r['protocol_rule'] = sgn if ci else 'inconclusive'
        out += rs
NE = pd.DataFrame(out); NE.to_csv('results_review5_noE.csv', index=False)

# 3. Test R^2
allr = pd.concat([A.load('runs')], ignore_index=True)
R2 = allr.groupby(['dataset', 'kind', 'model']).test_macro_r2.agg(['mean', 'median']).reset_index()
R2.to_csv('results_review5_testr2.csv', index=False)

# 4. Moments of the SDE
p = X.PAR; dt = X.T / X.N
mom = {}
for sigma in (0.1, 0.3):
    rng = np.random.default_rng(777)
    Y = np.tile(X.Y0, (4000, 1)).astype(float)
    vlog = []
    for i in range(X.N):
        dW = rng.normal(0, np.sqrt(dt), Y.shape)
        Y = np.maximum(Y + X.drift(Y.T, p).T * dt + sigma * Y * dW, 0.0)
        if (i + 1) % 256 == 0:
            vlog.append(float(np.var(np.log(np.maximum(Y[:, 0], 1e-12)))))
    E100 = Y[:, 4]
    mom[f'sigma={sigma}'] = dict(var_log_X_at_t25_50_75_100=vlog, cv_E100=float(E100.std() / E100.mean()),
                                 median_over_mean_E100=float(np.median(E100) / E100.mean()),
                                 sigma2_minus_2mu3=sigma ** 2 - 2 * p['m3'], sigma2_t100=sigma ** 2 * 100)
json.dump(mom, open('results_review5_moments.json', 'w'), indent=1)

pd.set_option('display.width', 250)
print(ST[['scenario', 'split', 'family', 'contrast', 'diff', 'protocol_rule', 'article_rule', 'bonferroni',
          'random_effects', 'signflip', 'all_agree']].round(3).to_string(index=False))
print('agree:', int(ST.all_agree.sum()), 'of', len(ST))
print(NE[['target', 'scenario', 'split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'article_rule', 'protocol_rule']].round(3).to_string(index=False))
print(R2.round(3).to_string(index=False))
print(json.dumps(mom, indent=1))
