"""Supplementary file of the AIMS manuscript, built from the result CSVs and run files."""
import pandas as pd, numpy as np
import analysis as A
SC = {'det': 'Deterministic', 'detalt': 'Deterministic, second state', 's0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
f3 = lambda x: (f"{x:.3f}").replace('-', '$-$')
pp = lambda x: '--' if pd.isna(x) else ('$<$0.001' if x < 0.001 else f"{x:.3f}")
def vv(r):
    v = r['verdict']
    if v == 'difference': v = 'Higher error' if r['diff'] > 0 else 'Lower error'
    return v[0].upper() + v[1:]
def ctab(D, cap, label, extra=None):
    L = [r"\begin{longtable}{@{}lllrcrl@{}}", f"\\caption{{{cap}}}\\label{{{label}}}\\\\", r"\toprule Setting & Split & Contrast & Difference & 95\% interval & Holm $p$ & Verdict\\\midrule\endhead"]
    for _, r in D.iterrows():
        L.append(f"{SC[r.scenario]} & {r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {vv(r)}\\\\")
    L.append(r"\bottomrule\end{longtable}")
    return '\n'.join(L)
df = pd.concat([A.load('runs'), A.load('runs_extra')], ignore_index=True)
df = df[df.dataset.isin(['det', 's0.1', 's0.3'])].drop_duplicates(subset=['dataset', 'path', 'kind', 'model', 'seed'])
out = [r"\documentclass[10pt,a4paper]{article}", r"\usepackage[margin=2cm]{geometry}", r"\usepackage{booktabs,longtable,amsmath}",
       r"\renewcommand{\thetable}{S\arabic{table}}", r"\pdfinfo{/Title (Supplementary file) /Author (Sabeen Parii)}", r"\begin{document}",
       r"\noindent{\large\bfseries Supplementary file}\\[4pt]\textbf{Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum surrogate of a breast cancer cardiotoxicity model}\\[6pt]",
       r"All errors are macro test NRMSE in original units unless stated. Verdicts follow Section 4.4 of the main text: a difference needs a 95\% interval that excludes zero and a Holm-adjusted $p$-value below 0.05; equivalence needs a 90\% interval within $\pm0.01$. Tables S4 to S11 are post hoc.\par\medskip\footnotesize"]
# S1 R2
g = df.groupby(['dataset', 'kind', 'model'])[['train_macro_r2', 'test_macro_r2']].mean().reset_index()
L = [r"\begin{longtable}{@{}lllrr@{}}", r"\caption{Mean coefficient of determination over runs on the training points and on the test window. The test window of the interpolation split lies on a plateau of most compartments, so its $R^2$ has small denominators and is often negative.}\label{s:r2}\\", r"\toprule Setting & Split & Model & Training $R^2$ & Test $R^2$\\\midrule\endhead"]
for _, r in g.iterrows():
    L.append(f"{SC[r.dataset]} & {r.kind} & {r.model} & {f3(r.train_macro_r2)} & {('%.2f' % r.test_macro_r2).replace('-', '$-$')}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
# S2 proportions
m4 = df[df.model.isin(['Q', 'Q0', 'TR', 'D'])]
L = [r"\begin{longtable}{@{}llrrr@{}}", r"\caption{Proportion of runs, matched by path and seed, in which Q had a lower test error than each control.}\label{s:share}\\", r"\toprule Setting & Split & Q $<$ TR & Q $<$ D & Q $<$ Q0\\\midrule\endhead"]
for (ds, k), gg in m4.groupby(['dataset', 'kind']):
    p = gg.pivot_table(index=['path', 'seed'], columns='model', values='test_macro_nrmse')
    L.append(f"{SC[ds]} & {k} & {(p.Q < p.TR).mean():.2f} & {(p.Q < p.D).mean():.2f} & {(p.Q < p.Q0).mean():.2f}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
# S3 compartments
c1 = pd.read_csv('results_review2_ext_compartments.csv').set_index('model'); c2 = pd.read_csv('results_review2_lin_compartments.csv').set_index(['head', 'model'])
L = [r"\begin{longtable}{@{}llrrrrr@{}}", r"\caption{Test NRMSE per compartment on deterministic extrapolation. Floor: the smallest error that any model with the sigmoid output can reach, because scaled targets above 1 cannot be predicted. Linear output: post hoc runs without the sigmoid. Scaled test targets outside $(0,1)$, which no model with the sigmoid can reach, made up 20\% of the deterministic extrapolation targets, all in compartment $E$, and on average 15\% at $\sigma=0.1$ and 14\% at $\sigma=0.3$ over the five paths.}\label{s:comp}\\", r"\toprule Output & Model & $X$ & $B$ & $C$ & $R$ & $E$\\\midrule\endhead"]
for m in ['Q', 'Q0', 'TR', 'D', 'QF', 'QF0', 'floor']:
    r = c1.loc[m]; L.append(f"Sigmoid & {m if m != 'floor' else 'Floor'} & " + ' & '.join(f3(r[f'test_nrmse_{n}']) for n in 'XBCRE') + r"\\")
for m in ['Q', 'Q0', 'TR', 'D']:
    r = c2.loc[('linear', m)]; L.append(f"Linear & {m} & " + ' & '.join(f3(r[f'test_nrmse_{n}']) for n in 'XBCRE') + r"\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
# S4 statistics
S = pd.read_csv('results_review2_stats.csv')
L = [r"\begin{longtable}{@{}lllrrccc@{}}", r"\caption{Sensitivity of the prespecified and amendment contrasts (post hoc). Unadjusted bootstrap $p$-value; simultaneous Bonferroni percentile interval at level $1-0.05/3$; random-effects 95\% interval with a $t$ quantile on $\min(P,S)-1$ degrees of freedom and its Holm-adjusted $p$-value. Q0$-$D and QF0$-$D are descriptive.}\label{s:stats}\\", r"\toprule Setting & Split & Contrast & Difference & Unadj.\ $p$ & Simultaneous interval & Random-effects interval & RE Holm $p$\\\midrule\endhead"]
for _, r in S.iterrows():
    L.append(f"{SC[r.scenario]} & {r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {pp(r.p_unadj)} & {f3(r.sim_lo)} to {f3(r.sim_hi)} & {f3(r.re_lo)} to {f3(r.re_hi)} & {pp(r.get('re_p_holm', np.nan))}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
E = pd.read_csv('results_extra_contrasts.csv')
out.append(ctab(E, 'Linear feature layer L in all settings, and the main models with the second initial state (post hoc).', 's:extra'))
R = pd.read_csv('results_review2_runs_contrasts.csv')
out.append(ctab(R[R.family == 'TRF'], 'Fixed-frequency trigonometric layer TRF with the spectrum of Q0 (post hoc).', 's:trf'))
out.append(ctab(R[R.family == 'LIN'], 'Linear output head without the sigmoid, deterministic data (post hoc).', 's:lin'))
P = R[R.family.str.startswith('PRED')].copy()
P['contrast'] = P.family.str.replace('PRED vs ', 'vs ').str.replace(', L', '') + ': ' + P.contrast
out.append(ctab(P, 'Noisy-data models scored against the deterministic trajectory or the mean of the five paths (post hoc). L$-$D is descriptive.', 's:pred'))
sel = pd.read_csv('results_review2_lr_selected.csv')
out.append(r"\noindent Learning rates chosen by the mean validation error over seeds: " + '; '.join(f"{r.kind} {r.model} {r.lr:g}" for _, r in sel.iterrows()) + r".\par\medskip")
out.append(ctab(R[R.family == 'LR selected'], 'Main contrasts with the learning rate of each model and split chosen on the validation window (post hoc).', 's:lr'))
F = pd.read_csv('results_review3_signflip.csv')
L = [r"\begin{longtable}{@{}lllrrrl@{}}", r"\caption{Exact paired sign-flip permutation test over the ten seeds, deterministic data, with all $2^{10}=1{,}024$ sign patterns (post hoc). Holm correction within each family of three contrasts; the verdict column repeats the verdict of the prespecified bootstrap rule.}\label{s:signflip}\\", r"\toprule Split & Family & Contrast & Difference & Sign-flip $p$ & Sign-flip Holm $p$ & Bootstrap verdict\\\midrule\endhead"]
for _, r in F.iterrows():
    fam = 'Protocol' if r.family == 'main' else 'Amendment'
    L.append(f"{r.split} & {fam} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {pp(r.p_signflip)} & {pp(r.p_signflip_holm)} & {vv(r) if r.p_holm < 0.05 or r.verdict != 'difference' else 'Inconclusive'}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
Dd = pd.read_csv('results_review3_detectable.csv')
L = [r"\begin{longtable}{@{}lllrrr@{}}", r"\caption{Difference detectable with 80\% power at a two-sided level of 0.05, computed as 2.8 bootstrap standard errors of each contrast (post hoc). Inconclusive contrasts rule out only differences larger than this value.}\label{s:detect}\\", r"\toprule Setting & Split & Contrast & Difference & Standard error & Detectable difference\\\midrule\endhead"]
for _, r in Dd.iterrows():
    L.append(f"{SC[r.scenario]} & {r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.se)} & {f3(r.detectable_80)}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
import re
def cont(t):
    m = re.search(r"(\\caption\{.*?\}\\label\{[^}]*\}\\\\)\n(\\toprule .*?\\\\)\\midrule\\endhead", t, re.S)
    if not m: return t
    h = m.group(2)
    return t.replace(m.group(0), m.group(1) + "\n" + h + r"\midrule\endfirsthead" + "\n" + r"\caption*{Table \thetable\ (continued)}\\" + "\n" + h + r"\midrule\endhead" + "\n" + r"\midrule\multicolumn{3}{@{}l}{\emph{Continued on next page}}\\\endfoot\bottomrule\endlastfoot", 1)
out = [cont(t) for t in out]
out = [t.replace(r"\bottomrule\end{longtable}", r"\end{longtable}") if r"\endlastfoot" in t else t for t in out]
out.append(r"\end{document}")
open('supplementary/supplementary.tex', 'w').write('\n\n'.join(out) + '\n')
