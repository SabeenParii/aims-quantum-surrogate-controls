"""Table 6: prespecified contrasts of Q and amendment contrasts of QF side by side. Verdict by the 95% interval, the
per-contrast rule of the protocol; Holm-adjusted p beside it (the benefit criterion of the protocol uses it)."""
import pandas as pd
R = pd.read_csv('results_review6_inference.csv'); R = R[R.paths == 5]
SET = {'det': 'Deterministic', 's0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
V = {'higher': 'Higher', 'lower': 'Lower', 'inconclusive': 'Inconcl.'}
def num(x): return ('$-$' if x < 0 else '') + f'{abs(x):.3f}'
def pv(x): return '$<$0.001' if x < 0.001 else f'{x:.3f}'
def cell(r):
    v = V[r.protocol_rule] + ('$^{\\ast}$' if r.protocol_rule != r.holm_inverted else '')
    return f"{num(r['diff'])} & {num(r.ci_lo)}, {num(r.ci_hi)} & {pv(r.p_inv_holm)} & {v}"
L = [r'\begin{table}[t]\centering\footnotesize',
     r'\caption{Prespecified contrasts of the circuit Q and amendment contrasts of the published circuit QF in macro test NRMSE, five paths per noise level. A positive difference means that the circuit had the larger error. Interval: 95\% bootstrap interval. Holm $p$: inverted bootstrap $p$-value, Holm-adjusted over the three contrasts of each setting and circuit. Verdict: the per-contrast rule of the protocol, a difference when the interval excludes zero; $^{\ast}$ inconclusive after Holm adjustment. The benefit criterion needs the contrasts with TR and D both below zero after Holm adjustment. No contrast was equivalent within $\pm0.01$.}\label{tab:contrasts}',
     r'\setlength{\tabcolsep}{2.5pt}', r'\begin{tabular}{lllrcrlrcrl}\toprule',
     r' & & & \multicolumn{4}{c}{Q, prespecified} & \multicolumn{4}{c}{QF, amendment}\\\cmidrule(lr){4-7}\cmidrule(lr){8-11}',
     r'Setting & Split & Against & Diff. & Interval & Holm $p$ & Verdict & Diff. & Interval & Holm $p$ & Verdict\\\midrule']
first_set = True
for sc in ('det', 's0.1', 's0.3'):
    if not first_set: L.append(r'\addlinespace')
    first = True
    for sp in ('INT', 'EXT'):
        for ref, lab in (('TR', 'TR'), ('D', 'D'), ('0', 'no CNOT')):
            q = R[(R.scenario == sc) & (R.split == sp) & (R.contrast == ('Q - Q0' if ref == '0' else f'Q - {ref}'))].iloc[0]
            f = R[(R.scenario == sc) & (R.split == sp) & (R.contrast == ('QF - QF0' if ref == '0' else f'QF - {ref}'))].iloc[0]
            L.append(f"{SET[sc] if first else ''} & {sp if ref == 'TR' else ''} & {lab} & {cell(q)} & {cell(f)}\\\\")
            first = False
    first_set = False
L += [r'\bottomrule\end{tabular}\end{table}']
open('manuscript/tab_contrasts.tex', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
