"""Writes manuscript/supp_r17_tables.tex: Tables S34 (training R^2), S35 (conditioning), S36 (patience 75)."""
import pandas as pd
T = pd.read_csv('results_r17_trainr2.csv'); C = pd.read_csv('results_r17_cond.csv')
P = pd.read_csv('results_r17_pat75.csv'); PL = pd.read_csv('results_r17_pat75_levels.csv')
DS = {'det': 'Deterministic', 's0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
def lt(cap, label, head, rows, spec):
    h = ' & '.join(head) + '\\\\'
    return ('\\begin{longtable}{@{}' + spec + '@{}}\n\\caption{' + cap + '}\\label{' + label + '}\\\\\n\\toprule ' + h + '\\midrule\\endfirsthead\n'
            '\\caption*{Table \\thetable\\ (continued)}\\\\\n\\toprule ' + h + '\\midrule\\endhead\n'
            '\\midrule\\multicolumn{3}{@{}l}{\\emph{Continued on next page}}\\\\\\endfoot\\bottomrule\\endlastfoot\n' + '\n'.join(rows) + '\n\\end{longtable}\n')
out = []
rows = [f"{DS[r.dataset]} & {r.split} & {r.model} & {r.n} & {r['mean']:.3f} & {r['median']:.3f} & {r['min']:.3f}\\\\" for _, r in T.iterrows()]
out.append(lt('Macro training $R^2$ of every model in every setting, main and amendment runs (post hoc; plan r17, no new runs). Ten runs per model on deterministic data and 25 on noisy data.',
              's:trainr2', ['Data', 'Split', 'Model', 'Runs', 'Mean', 'Median', 'Minimum'], rows, 'lllrrrr'))
rows = [f"{r.split} & {r.model} & {r.median_cond:.2g} & {r.min_cond:.2g} & {r.max_cond:.2g}\\\\" for _, r in C.iterrows()]
out.append(lt('Condition number of the matrix of a constant column and the 15 features on the training points, trained feature parameters of the ten deterministic main runs (post hoc; plan r17, no new runs).',
              's:cond', ['Split', 'Model', 'Median', 'Minimum', 'Maximum'], rows, 'llrrr'))
rows = []
for _, r in P.iterrows():
    rows.append(f"{r.split} & {r.contrast.replace(' - ', '$-$')} & {r['diff']:.3f} & {r.ci_lo:.3f} to {r.ci_hi:.3f} & {r.p_holm:.3f} & {r.holm_verdict}\\\\")
rows.append('\\midrule')
for _, r in PL.iterrows():
    rows.append(f"{r.kind} & {r.model}, mean test NRMSE & {r.test:.3f} & with patience 250: {r.test_val:.3f} & & \\\\")
out.append(lt('Deterministic runs with the published learning-rate patience of 75 evaluations instead of 250 (post hoc; plan r17, ten seeds per model and split, 80 runs). Holm $p$ adjusted over the three contrasts of a split.',
              's:pat75', ['Split', 'Contrast', 'Difference', '95\\% interval', 'Holm $p$', 'Verdict'], rows, 'llrlrl'))
open('manuscript/supp_r17_tables.tex', 'w').write('\n'.join(out).replace('nan', '--'))
print('ok')
