"""Supplementary file of the AIMS manuscript, built from the result CSVs and run files."""
import pandas as pd, numpy as np
import analysis as A
SC = {'det': 'Deterministic', 'detalt': 'Deterministic, second state', 's0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
f3 = lambda x: (f"{x:.3f}").replace('-', '$-$')
pp = lambda x: '--' if pd.isna(x) else ('$<$0.001' if x < 0.001 else f"{x:.3f}")
def vv(r):
    v = r['verdict']
    if v == 'difference':
        v = 'Higher error' if r['diff'] > 0 else 'Lower error'
        if 'ci90_lo' in r and pd.notna(r.get('ci90_lo')) and r['ci90_lo'] > -0.01 and r['ci90_hi'] < 0.01: v += ', in margin'
    return v[0].upper() + v[1:]
def iv(r):
    v = 'Higher error' if r['ci_lo'] > 0 else 'Lower error' if r['ci_hi'] < 0 else 'Inconclusive'
    if v == 'Inconclusive' and 'ci90_lo' in r and pd.notna(r.get('ci90_lo')) and r['ci90_lo'] > -0.01 and r['ci90_hi'] < 0.01: v = 'Equivalent'
    elif v != 'Inconclusive' and 'ci90_lo' in r and pd.notna(r.get('ci90_lo')) and r['ci90_lo'] > -0.01 and r['ci90_hi'] < 0.01: v += ', in margin'
    return v
def ctab(D, cap, label, extra=None):
    L = [r"\begingroup\setlength{\tabcolsep}{3pt}\begin{longtable}{@{}lllrcrll@{}}", f"\\caption{{{cap}}}\\label{{{label}}}\\\\", r"\toprule Setting & Split & Contrast & Difference & 95\% interval & Holm $p$ & Interval verdict & Holm verdict\\\midrule\endhead"]
    for _, r in D.iterrows():
        L.append(f"{SC[r.scenario]} & {r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {iv(r)} & {vv(r)}\\\\")
    L.append(r"\bottomrule\end{longtable}\endgroup")
    return '\n'.join(L)
df = pd.concat([A.load('runs'), A.load('runs_extra')], ignore_index=True)
df = df[df.dataset.isin(['det', 's0.1', 's0.3'])].drop_duplicates(subset=['dataset', 'path', 'kind', 'model', 'seed'])
out = [r"\documentclass[10pt,a4paper]{article}", r"\usepackage[margin=2cm]{geometry}", r"\usepackage{booktabs,longtable,amsmath,graphicx}",
       r"\renewcommand{\thetable}{S\arabic{table}}", r"\pdfinfo{/Title (Supplementary file 1) /Author (Sabeen Parii)}", r"\begin{document}",
       r"\noindent{\large\bfseries Supplementary file 1}\\[4pt]\textbf{Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum surrogate of a cardiotoxicity model}\\[6pt]",
       r"All errors are macro test NRMSE in original units unless stated. Holm $p$ is the $p$-value obtained by inverting the percentile interval, Holm-adjusted within each family (Section 4.4 of the main text). Every contrast table gives two verdicts. The interval verdict is the per-contrast rule of the protocol, a difference when the 95\% interval excludes zero. The Holm verdict is the Holm-adjusted test that the benefit criterion of the protocol uses, a difference when the Holm-adjusted $p$-value is below 0.05 (Section 4.4 of the main text). Equivalence needs a 90\% interval within $\pm0.01$. Tables S4 to S33 are post hoc.\par\medskip\footnotesize"]
out.append(r"\section*{S1. Tables}")
# S1 R2
g = df.groupby(['dataset', 'kind', 'model']).agg(train=('train_macro_r2', 'mean'), test=('test_macro_r2', 'mean'), test_med=('test_macro_r2', 'median'),
    nr=('test_macro_nrmse', 'mean'), nr_sd=('test_macro_nrmse', 'std'), n=('test_macro_nrmse', 'size'), sec=('seconds', 'mean')).reset_index()
fr = lambda x: f"{x:.2f}".replace('-', '$-$') if abs(x) < 1000 else f"{x:.2e}".replace('-', '$-$')
L = [r"\begin{longtable}{@{}lllrrrrr@{}}", r"\caption{Secondary outcomes of the protocol and run cost, mean over runs. Test $R^2$ (mean and median) is reported as fixed in the protocol, but the test windows lie on plateaus of most compartments, so its denominators are tiny and its values are dominated by them; the test error is given as NRMSE in Table 4 of the main text. MC SE: Monte Carlo standard error of the mean test NRMSE, the standard deviation over runs divided by the square root of their number. Seconds: mean training time per run on one core.}\label{s:r2}\\", r"\toprule Setting & Split & Model & Training $R^2$ & Test $R^2$ & Median test $R^2$ & MC SE & Seconds\\\midrule\endhead"]
for _, r in g.iterrows():
    L.append(f"{SC[r.dataset]} & {r.kind} & {r.model} & {f3(r.train)} & {fr(r.test)} & {fr(r.test_med)} & {r.nr_sd / r.n ** 0.5:.3f} & {r.sec:.1f}\\\\")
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
S = pd.read_csv('results_review4_stats.csv')
L = [r"\begin{longtable}{@{}lllrrccc@{}}", r"\caption{Sensitivity of the prespecified and amendment contrasts (post hoc). All quantities come from the same 10,000 bootstrap replicates as Table 5 of the main text (generator seeds 2026 for the protocol, 20261201 for the amendment and 2028 for the descriptive contrasts), so the Holm-adjusted values of the main text follow from the unadjusted values here. Monte Carlo standard error of a bootstrap $p$-value: at most 0.005. Unadjusted bootstrap $p$-value; simultaneous Bonferroni percentile interval at level $1-0.05/3$; random-effects 95\% interval with a $t$ quantile on $\min(P,S)-1$ degrees of freedom and its Holm-adjusted $p$-value. Q0$-$D, QF0$-$D and QF$-$Q are descriptive.}\label{s:stats}\\", r"\toprule Setting & Split & Contrast & Difference & Unadj.\ $p$ & Simultaneous interval & Random-effects interval & RE Holm $p$\\\midrule\endhead"]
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
M4 = pd.read_csv('results_review4_macro4.csv')
L = [r"\begin{longtable}{@{}llrrrrrr@{}}", r"\caption{Mean test NRMSE over the compartments $X$, $B$, $C$ and $R$ only, which the sigmoid output can always reach (post hoc).}\label{s:macro4}\\", r"\toprule Setting & Split & Q & Q0 & TR & D & QF & QF0\\\midrule\endhead"]
for _, r in M4.iterrows():
    L.append(f"{SC[r.dataset]} & {r.kind} & " + ' & '.join(f3(r[m_]) for m_ in ('Q', 'Q0', 'TR', 'D', 'QF', 'QF0')) + "\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
FT = pd.read_csv('results_review4_fit.csv')
L = [r"\begin{longtable}{@{}lrrrr@{}}", r"\caption{Least-squares fits of the deterministic trajectories on the training points of the extrapolation split within fixed feature sets (post hoc). Ridge penalty chosen per compartment on the validation window; tanh features drawn as at the initialization of D and averaged over 100 draws. Errors are NRMSE as in the main text.}\label{s:fit}\\", r"\toprule Feature set & Features & Training & Extrapolation & Extrapolation, $E$\\\midrule\endhead"]
for _, r in FT.iterrows():
    L.append(f"{r.basis} & {r.n_features} & {f3(r.train)} & {f3(r.extrap)} & {f3(r.extrap_E)}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
P20 = pd.read_csv('results_paths20_contrasts.csv')
L = [r"\begingroup\setlength{\tabcolsep}{3.5pt}\begin{longtable}{@{}llllrcccll@{}}", r"\caption{Noisy data with 20 sample paths per noise level (post hoc; posthoc\_paths20\_plan.txt, written before its runs): the five prespecified paths and 15 new paths, five model seeds each. Crossed bootstrap over paths and seeds; Holm correction within each family of three contrasts and setting. Detectable: difference detectable with 80\% power, 2.8 bootstrap standard errors.}\label{s:paths20}\\", r"\toprule Setting & Split & Family & Contrast & Difference & 95\% interval & Holm $p$ & Detectable & Interval & Holm\\\midrule\endhead"]
for _, r in P20.iterrows():
    fam = 'Protocol' if r.family == 'main' else 'Amendment'
    L.append(f"{SC[r.scenario]} & {r.split} & {fam} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {f3(r.detectable_80)} & {iv(r)} & {vv(r)}\\\\")
L.append(r"\bottomrule\end{longtable}\endgroup"); out.append('\n'.join(L))
NE = pd.read_csv('results_review5_noE.csv')
L = [r"\begingroup\setlength{\tabcolsep}{3.5pt}\begin{longtable}{@{}lllllrccll@{}}", r"\caption{Noisy data with 20 paths per noise level, scored without $E$ (mean NRMSE of $X$, $B$, $C$ and $R$) and on $E$ alone (post hoc). Crossed bootstrap over paths and seeds, Holm correction within each family of three contrasts, setting and target.}\label{s:noE}\\", r"\toprule Target & Setting & Split & Family & Contrast & Difference & 95\% interval & Holm $p$ & Interval & Holm\\\midrule\endhead"]
for _, r in NE.iterrows():
    fam = 'Protocol' if r.family == 'main' else 'Amendment'
    tg = 'Without $E$' if r.target == 'noE' else '$E$ alone'
    v = {'higher': 'Higher error', 'lower': 'Lower error', 'inconclusive': 'Inconclusive'}[r.article_rule]
    L.append(f"{tg} & {SC[r.scenario]} & {r.split} & {fam} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {iv(r)} & {v}\\\\")
L.append(r"\bottomrule\end{longtable}\endgroup"); out.append('\n'.join(L))
import os
if os.path.exists('results_scaling_contrasts.csv'):
    QS = pd.read_csv('results_scaling_contrasts.csv')
    L = [r"\begin{longtable}{@{}llrcrll@{}}", r"\caption{Circuit QS with trainable input scaling on deterministic data (post hoc, plan written before the runs; ten seeds; 1,169 parameters against 1,154 for the controls). Mean macro test NRMSE of QS: 0.048 on INT and 0.412 on EXT. Learned scales: median 0.97, 90\% between 0.68 and 1.25, range 0.26 to 1.62. Holm correction within each split. Verdict: Holm-adjusted test of Section 4.4 of the main text; interval alone: 95\% interval excludes zero.}\label{s:qs}\\", r"\toprule Split & Contrast & Difference & 95\% interval & Holm $p$ & Verdict & Interval alone\\\midrule\endhead"]
    for _, r in QS.iterrows():
        v = {'higher': 'Higher error', 'lower': 'Lower error', 'inconclusive': 'Inconclusive'}
        L.append(f"{r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {v[r.article_rule]} & {v[r.protocol_rule]}\\\\")
    L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
V6 = {'higher': 'Higher error', 'lower': 'Lower error', 'inconclusive': 'Inconclusive'}
for fn, lab, cap in (
    ('results_osc', 's:osc', r"Positive control for the spectral check: periodically forced model, deterministic data (post hoc, plan written before the runs; ten seeds). Each compartment is a sinusoid whose frequency lies inside the spectrum of Q and outside that of Q0. Holm correction over three contrasts within each split. Verdict: Holm-adjusted test of Section 4.4 of the main text; interval alone: 95\% interval excludes zero."),
    ('results_long', 's:long', r"Longer training: cap of 20,000 epochs instead of 5,000, deterministic data (post hoc, plan written before the runs; ten seeds). Holm correction over four contrasts within each split. Verdicts as in Table S17.")):
    if not os.path.exists(fn + '_contrasts.csv'):
        continue
    C = pd.read_csv(fn + '_contrasts.csv'); Lv = pd.read_csv(fn + '_levels.csv')
    L = [r"\begin{longtable}{@{}llrcrll@{}}", r"\caption{" + cap + r"}\label{" + lab + r"}\\", r"\toprule Split & Contrast & Difference & 95\% interval & Holm $p$ & Verdict & Interval alone\\\midrule\endhead"]
    for _, r in C.iterrows():
        L.append(f"{r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_inv_holm)} & {V6[r.holm_inverted]} & {V6[r.protocol_rule]}\\\\")
    L.append(r"\midrule\multicolumn{7}{@{}l}{Mean test NRMSE (training $R^2$; share of runs at the epoch cap; median best epoch)}\\")
    for _, r in Lv.iterrows():
        extra = f"; change from 5,000 epochs {f3(r.change)}" if 'change' in Lv and pd.notna(r.get('change')) else ''
        L.append(f"{r.kind} & {r.model} & {f3(r.test_nrmse)} & \\multicolumn{{4}}{{l}}{{({r.train_r2:.3f}; {r.at_cap:.1f}; {int(r.best_epoch)}{extra})}}\\\\")
    L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
exec(open('supp_r7_block.py').read())
exec(open('supp_r9_block.py').read())
exec(open('supp_r10_block.py').read())
_m = open('supp_r9_methods.tex').read()
for a, b in ((r"Table~\ref{tab:checks}", "Table 6 of the main text"), (r"Proposition~\ref{prop:spectrum}", "Proposition 3.1 of the main text"),
             (r"Corollary~\ref{cor:degree}", "Corollary 3.2 of the main text"), (r"Proposition~\ref{prop:pauli}", "Proposition 3.3 of the main text")):
    _m = _m.replace(a, b)
assert '\\ref' not in _m
_s2 = open('supp_r8_text.tex').read()
_h = r"\section*{S2. Details of the post hoc checks}"
assert _s2.startswith(_h)
out.append(_h + "\n\\paragraph{Models and settings}" + _m + _s2[len(_h):])
if os.path.exists('supp_r9_text.tex'): out.append(open('supp_r9_text.tex').read())
if os.path.exists('supp_r10_text.tex'): out.append(open('supp_r10_text.tex').read())
if os.path.exists('supp_r11_text.tex'): out.append(open('supp_r11_text.tex').read())
import re
def cont(t):
    m = re.search(r"(\\caption\{.*?\}\\label\{[^}]*\}\\\\)\n(\\toprule .*?\\\\)\\midrule\\endhead", t, re.S)
    if not m: return t
    h = m.group(2)
    return t.replace(m.group(0), m.group(1) + "\n" + h + r"\midrule\endfirsthead" + "\n" + r"\caption*{Table \thetable\ (continued)}\\" + "\n" + h + r"\midrule\endhead" + "\n" + r"\midrule\multicolumn{3}{@{}l}{\emph{Continued on next page}}\\\endfoot\bottomrule\endlastfoot", 1)
out = [cont(t) for t in out]
out = [t.replace(r"\bottomrule\end{longtable}", r"\end{longtable}") if r"\endlastfoot" in t else t for t in out]
out.append(r"\end{document}")
open('manuscript/supplementary.tex', 'w').write('\n\n'.join(out) + '\n')
