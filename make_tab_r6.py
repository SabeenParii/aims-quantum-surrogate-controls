"""Tables 5 and 6 with the protocol rule as primary and the Holm-adjusted inverted test beside it (sixth review)."""
import pandas as pd
R = pd.read_csv('results_review6_inference.csv')
SET = {'det': 'Deterministic', 's0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
V = {'higher': 'Higher error', 'lower': 'Lower error', 'inconclusive': 'Inconclusive'}
def num(x): return ('$-$' if x < 0 else '') + f'{abs(x):.3f}'
def pv(x): return '$<$0.001' if x < 0.001 else f'{x:.3f}'
def table(fam, label, caption):
    X = R[(R.family == fam) & (R.paths == 5)]
    L = [r'\begin{table}[t]\centering\small', r'\caption{' + caption + '}\\label{' + label + '}', r'\setlength{\tabcolsep}{4pt}',
         r'\begin{tabular}{lllrcrll}\toprule',
         r'Setting & Split & Contrast & Difference & 95\% interval & Holm $p$ & Protocol rule & Holm-adjusted\\\midrule']
    prev = None
    for sc in ('det', 's0.1', 's0.3'):
        if prev is not None: L.append(r'\addlinespace')
        first = True
        for sp in ('INT', 'EXT'):
            for r in X[(X.scenario == sc) & (X.split == sp)].itertuples():
                c = r.contrast.replace(' - ', '$-$')
                L.append(f"{SET[sc] if first else ''} & {sp} & {c} & {num(r.diff)} & {num(r.ci_lo)} to {num(r.ci_hi)} & {pv(r.p_inv_holm)} & {V[r.protocol_rule]} & {V[r.holm_inverted]}\\\\")
                first = False
        prev = sc
    L += [r'\bottomrule\end{tabular}\end{table}']
    return '\n'.join(L) + '\n'
cap5 = ('Prespecified contrasts of Q in macro test NRMSE, five paths per noise level. A positive difference means that Q had the '
        'larger error. Protocol rule, the primary verdict: the 95\\% percentile interval excludes zero. Holm $p$: the $p$-value '
        'obtained by inverting the percentile interval, Holm-adjusted over the three contrasts of each setting; Holm-adjusted: '
        'this $p$-value below 0.05 (Section~\\ref{sec:rules}). No contrast was equivalent within $\\pm0.01$.')
cap6 = 'Contrasts of the exact published circuit QF from the amendment, read as in Table~\\ref{tab:contrasts}.'
open('manuscript/tab_contrasts.tex', 'w').write(table('main', 'tab:contrasts', cap5))
open('manuscript/tab_amend.tex', 'w').write(table('amend', 'tab:amend', cap6))
