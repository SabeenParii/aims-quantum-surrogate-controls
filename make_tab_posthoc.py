"""Table 4 of the manuscript: selected post hoc contrasts (full results in the supplementary file)."""
import pandas as pd
E = pd.read_csv('results_extra_contrasts.csv'); R = pd.read_csv('results_review2_runs_contrasts.csv')
SC = {'det': 'Deterministic', 'detalt': 'Deterministic', 's0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
V = {'difference': None, 'equivalent': 'Equivalent', 'inconclusive': 'Inconclusive'}
def row(check, r):
    v = r.verdict if r.verdict != 'difference' else ('Higher error' if r['diff'] > 0 else 'Lower error')
    v = v[0].upper() + v[1:]
    c = r.contrast.replace(' - ', '$-$')
    f = lambda x: f"{x:.3f}".replace('-', '$-$')
    p = '$<$0.001' if r.p_holm < 0.001 else f"{r.p_holm:.3f}"
    return f"{check} & {SC[r.scenario]} & {r.split} & {c} & {f(r['diff'])} & {f(r.ci_lo)} to {f(r.ci_hi)} & {p} & {v}\\\\"
rows = []
pick = lambda D, fam, sc, con: D[(D.get('family', fam) == fam) & (D.scenario == sc) & (D.contrast == con)] if 'family' in D else D[(D.scenario == sc) & (D.contrast == con)]
for sp in ('INT', 'EXT'):
    rows.append(row('Second initial state', E[(E.scenario == 'detalt') & (E.split == sp) & (E.contrast == 'Q - D')].iloc[0]))
for sp in ('INT', 'EXT'):
    rows.append(row('Linear layer L', E[(E.scenario == 'det') & (E.split == sp) & (E.contrast == 'L - D')].iloc[0]))
for fam, lab in (('LR selected', 'Learning rate chosen'), ('LIN', 'Linear output')):
    for sp in ('INT', 'EXT'):
        rows.append(row(lab, R[(R.family == fam) & (R.scenario == 'det') & (R.split == sp) & (R.contrast == 'Q - D')].iloc[0]))
for con in ('TRF - D', 'Q - TRF', 'Q0 - TRF'):
    for sp in ('INT', 'EXT'):
        rows.append(row('Fixed frequencies, TRF', R[(R.family == 'TRF') & (R.scenario == 'det') & (R.split == sp) & (R.contrast == con)].iloc[0]))
for sc in ('s0.1', 's0.3'):
    for sp in ('INT', 'EXT'):
        rows.append(row('Deterministic target', R[(R.family == 'PRED vs deterministic') & (R.scenario == sc) & (R.split == sp) & (R.contrast == 'Q - D')].iloc[0]))
P20 = pd.read_csv('results_paths20_contrasts.csv')
for sc in ('s0.1', 's0.3'):
    for sp in ('INT', 'EXT'):
        rows.append(row('20 paths per noise level', P20[(P20.family == 'main') & (P20.scenario == sc) & (P20.split == sp) & (P20.contrast == 'Q - D')].iloc[0]))
QS = pd.read_csv('results_scaling_contrasts.csv').assign(scenario='det')
QS['verdict'] = QS.article_rule.map({'higher': 'difference', 'lower': 'difference', 'inconclusive': 'inconclusive'})
for con in ('QS - D', 'QS - Q'):
    for sp in ('INT', 'EXT'):
        rows.append(row('Trainable scaling QS', QS[(QS.split == sp) & (QS.contrast == con)].iloc[0]))
SC['osc'] = 'Forced model'
for f, lab, sc, cons in (('results_long_contrasts.csv', 'Longer training', 'det', ('Q - D',)), ('results_osc_contrasts.csv', 'Positive control', 'osc', ('Q - D', 'Q - Q0'))):
    T = pd.read_csv(f); T['scenario'] = sc; T['p_holm'] = T.p_inv_holm
    T['verdict'] = T.holm_inverted.map({'higher': 'difference', 'lower': 'difference', 'inconclusive': 'inconclusive'})
    for con in cons:
        for sp in ('INT', 'EXT'):
            rows.append(row(lab, T[(T.split == sp) & (T.contrast == con)].iloc[0]))
TW = pd.read_csv('results_r7_trw.csv'); TW = TW[TW.contrast == 'Q - TRW'].copy(); TW['scenario'] = 'osc'
TW['verdict'] = TW.holm_verdict.map({'higher': 'difference', 'lower': 'difference', 'inconclusive': 'inconclusive'})
for sp in ('INT', 'EXT'):
    rows.append(row('Wider TR initialization', TW[TW.split == sp].iloc[0]))
out = [r"\begin{table}[t]\centering\footnotesize",
       r"\caption{Selected post hoc checks, read as in Table~\ref{tab:contrasts}; each check has its own Holm family. A positive difference means that the first model had the larger error. The supplementary file gives every contrast of every check.}\label{tab:posthoc}",
       r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{llllrcrl}\toprule",
       r"Check & Setting & Split & Contrast & Difference & 95\% interval & Holm $p$ & Verdict\\\midrule"]
prev = None
for r in rows:
    chk = r.split(' & ')[0]
    if prev is not None and chk != prev: out.append(r"\addlinespace")
    out.append(r if chk != prev else ' & ' + r.split(' & ', 1)[1]); prev = chk
out += [r"\bottomrule\end{tabular}", r"\end{table}"]
open('manuscript/tab_posthoc.tex', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
