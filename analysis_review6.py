"""Sixth pre-submission review: one coherent inferential method (post hoc).
The p value (analysis.boot_p) is obtained by inverting the percentile interval of the same bootstrap draws: p = 2 min(share of draws <= 0,
share of draws >= 0), with the (k+1)/(B+1) correction. A 95% percentile interval excludes zero exactly when p < 0.05, so
interval and test are dual. Holm correction of these p values gives the multiplicity-adjusted version of the protocol rule.
The draws are regenerated with the original random numbers (SeedSequence(2026) for the prespecified family,
SeedSequence(20261201) for the amendment, SeedSequence(20261202) for the 20-path extension, in the original order), and the
reproduced intervals are checked against the stored ones.
Writes results_review6_inference.csv."""
import numpy as np
import pandas as pd
import analysis as A

INV = {}
_inv = A.boot_p


def inv_p(draws, est):
    INV['last'] = _inv(draws, est)              # inverted p (analysis.boot_p)
    return A.boot_p_centred(draws, est)         # centred p, kept for the earlier conjunctive rule


A.boot_p = inv_p


def fam(df, scen, kind, pairs, rng, extra=()):
    rs = []
    for a, b in pairs:
        r = A.contrast(df, scen, kind, a, b, rng); r['p_inv'] = INV['last']; rs.append(r)
    for r, ph, pi in zip(rs, A.holm([r['p'] for r in rs]), A.holm([r['p_inv'] for r in rs])):
        r['p_holm_centred'] = ph; r['p_inv_holm'] = pi
    for a, b in extra:                      # descriptive contrasts that consume random numbers in the original order
        A.contrast(df, scen, kind, a, b, rng)
    return rs


rows = []
runs = A.load('runs')
rng = np.random.default_rng(np.random.SeedSequence(2026))
for scen in ('det', 's0.1', 's0.3'):
    for kind in ('INT', 'EXT'):
        rows += [r | {'family': 'main', 'paths': 5} for r in fam(runs, scen, kind, A.CONTRASTS, rng)]
rng = np.random.default_rng(np.random.SeedSequence(20261201))
for scen in ('det', 's0.1', 's0.3'):
    for kind in ('INT', 'EXT'):
        rows += [r | {'family': 'amend', 'paths': 5} for r in fam(runs, scen, kind, [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')], rng, extra=[('QF', 'Q')])]
new = A.load('runs_paths20')
df20 = pd.concat([runs[runs.dataset != 'det'], new], ignore_index=True)
settings = [(s, k) for s in ('s0.1', 's0.3') for k in ('INT', 'EXT')]
for (scen, kind), sq in zip(settings, np.random.SeedSequence(20261202).spawn(4)):
    rng = np.random.default_rng(sq)
    for f, pairs in (('main', A.CONTRASTS), ('amend', [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')])):
        rows += [r | {'family': f, 'paths': 20} for r in fam(df20, scen, kind, pairs, rng)]
R = pd.DataFrame(rows)
for r in ('protocol', 'adjusted', 'conjunctive'):
    pass
exc = (R.ci_lo > 0) | (R.ci_hi < 0)
sgn = np.where(R['diff'] > 0, 'higher', 'lower')
R['protocol_rule'] = np.where(exc, sgn, 'inconclusive')
R['holm_inverted'] = np.where(R.p_inv_holm < 0.05, sgn, 'inconclusive')
R['conjunctive'] = np.where(exc & (R.p_holm_centred < 0.05), sgn, 'inconclusive')
R['equivalent'] = (R.ci90_lo > -A.MARGIN) & (R.ci90_hi < A.MARGIN)
R['se'] = (R.ci_hi - R.ci_lo) / 3.92
# reproduction check against stored files
chk = []
for f, path in (('main', 'results/contrasts.csv'), ('amend', 'results_amend1/contrasts.csv')):
    S = pd.read_csv(path)
    m = R[(R.family == f) & (R.paths == 5)].merge(S, on=['scenario', 'split', 'contrast'], suffixes=('', '_s'))
    chk.append(float(np.abs(m.ci_lo - m.ci_lo_s).max())); chk.append(float(np.abs(m.ci_hi - m.ci_hi_s).max()))
S = pd.read_csv('results_paths20_contrasts.csv')
m = R[R.paths == 20].merge(S, on=['scenario', 'split', 'contrast'], suffixes=('', '_s'))
chk.append(float(np.abs(m.ci_lo - m.ci_lo_s).max()))
assert max(chk) < 1e-12, chk
assert ((R.p_inv < 0.05) == exc).all()
R.to_csv('results_review6_inference.csv', index=False)
pd.set_option('display.width', 250)
print(R[['family', 'paths', 'scenario', 'split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_inv', 'p_inv_holm', 'p_holm_centred',
         'protocol_rule', 'holm_inverted', 'conjunctive', 'equivalent']].round(4).to_string(index=False))
for p in (5, 20):
    X = R[R.paths == p]
    print(p, {c: X[c].value_counts().to_dict() for c in ('protocol_rule', 'holm_inverted', 'conjunctive')})
