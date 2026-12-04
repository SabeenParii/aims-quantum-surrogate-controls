"""Writes manuscript/supp_r18_tables.tex: Tables S37 (effective spectrum), S38 (noisy contrasts without nearly constant fits),
S39 (noisy data with selection by the training loss, when its runs are complete)."""
import os
import pandas as pd
from make_supp_r17 import lt
DS = {'s0.1': '$\\sigma=0.1$', 's0.3': '$\\sigma=0.3$'}
out = []
S = pd.read_csv('results_r18_spectrum.csv')
g = S.groupby(['model', 'split'])
rows = []
for (m, sp), d in g:
    rows.append(f"{m} & {sp} & {len(d)} & {d.share_above_3pi.mean():.3f} ({d.share_above_3pi.min():.3f} to {d.share_above_3pi.max():.3f}) & "
                f"{d.share_above_5pi.mean():.3f} ({d.share_above_5pi.min():.3f} to {d.share_above_5pi.max():.3f})\\\\")
out.append(lt('Effective spectrum of the trained features (post hoc; plan of 5 December 2026, item 3, no new runs). Share of the variance of a feature, without its constant term, at angular frequencies in $s$ above $3\\pi$ and $5\\pi$; mean (range) over the 15 features of the ten deterministic runs per split. Features of Q and Q0 were expanded over their period of 2, those of QF and QF0 over their period of 80.',
              's:spectrum', ['Model', 'Split', 'Features', 'Above $3\\pi$', 'Above $5\\pi$'], rows, 'llrll'))
def con(path, cap, label):
    C = pd.read_csv(path)
    rows = [f"{DS[r.scenario]} & {r.split} & {r.contrast.replace(' - ', '$-$')} & {r['diff']:.3f} & {r.ci_lo:.3f} to {r.ci_hi:.3f} & {r.p_holm:.3f} & {r.interval_verdict} & {r.holm_verdict} & {int(r.n_cells)}\\\\"
            for _, r in C.iterrows()]
    return lt(cap, label, ['Data', 'Split', 'Contrast', 'Difference', '95\\% interval', 'Holm $p$', 'Interval', 'Holm', 'Cells'], rows, 'lllrlrllr')
out.append(con('results_r18_noconst.csv', 'Noisy main-study contrasts after removing every run with a negative macro training $R^2$ (post hoc; plan of 5 December 2026, item 2, no new runs). A contrast uses the cells of path and seed in which both models remain (Cells, of 25). Bootstrap over paths and seeds; replicates whose resampled cells were all removed are dropped. Holm $p$ adjusted over the three contrasts of Q or of QF in a setting.', 's:noconst'))
if os.path.exists('results_r18_noisysel.csv'):
    out.append(con('results_r18_noisysel.csv', 'Noisy data with the weights, the learning-rate halving and the early stopping driven by the training loss (post hoc; plan of 5 December 2026, item 1, 600 new runs). Holm $p$ adjusted over the three contrasts of Q or of QF in a setting.', 's:noisysel'))
open('manuscript/supp_r18_tables.tex', 'w').write('\n'.join(out).replace('nan', '--'))
print('ok', len(out))
