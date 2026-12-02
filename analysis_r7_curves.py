"""Post hoc check 2 of posthoc_r7_plan.txt: summary of the recorded training curves and Figure S1.
Writes results_r7_curves.csv and figures/figS1_curves.pdf."""
import glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

runs = [json.load(open(f)) for f in sorted(glob.glob('runs_curves/*.json'))]
assert len(runs) == 80 and all(r['reproduced'] for r in runs)
rows, curves = [], {}
for r in runs:
    h = np.array(r['history'])
    fin = h[-1, 1]
    e1 = int(h[np.argmax(h[:, 1] <= 1.01 * fin), 0])
    rows.append(dict(split=r['kind'], model=r['model'], seed=r['seed'], final_loss=fin, epoch_1pct=e1, best_epoch=r['best_epoch'],
                     epochs=r['epochs'], test=r['test_macro_nrmse']))
    curves.setdefault((r['kind'], r['model']), []).append(h)
D = pd.DataFrame(rows)
T = D.groupby(['split', 'model']).agg(final_loss=('final_loss', 'median'), epoch_1pct=('epoch_1pct', 'median'), best_epoch=('best_epoch', 'median'),
                                       epochs=('epochs', 'median'), test=('test', 'mean')).reset_index()
T['split'] = pd.Categorical(T.split, ['INT', 'EXT']); T['model'] = pd.Categorical(T.model, ['Q', 'Q0', 'TR', 'D'])
T = T.sort_values(['split', 'model']); T.to_csv('results_r7_curves.csv', index=False)
plt.rcParams.update({'font.size': 9, 'font.family': 'serif'})
fig, axs = plt.subplots(1, 2, figsize=(7, 2.9), sharey=True)
col = {'Q': '#7b3294', 'Q0': '#7d7d7d', 'TR': '#1b6ca8', 'D': '#c0392b'}
for a, kind in zip(axs, ('INT', 'EXT')):
    for m in ('Q', 'Q0', 'TR', 'D'):
        H = curves[(kind, m)]
        grid = np.arange(10, 5001, 10)
        tr = np.array([np.interp(grid, h[:, 0], h[:, 1], right=np.nan) for h in H])
        va = np.array([np.interp(grid, h[:, 0], h[:, 2], right=np.nan) for h in H])
        a.plot(grid, np.nanmedian(tr, 0), color=col[m], lw=1.3, label=m)
        a.plot(grid, np.nanmedian(va, 0), color=col[m], lw=1.0, ls='--')
    a.set_xscale('log'); a.set_yscale('log'); a.set_xlabel('epoch'); a.set_title('interpolation' if kind == 'INT' else 'extrapolation')
axs[0].set_ylabel('loss (scaled targets)'); axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig('figures/figS1_curves.pdf')
pd.set_option('display.width', 200); print(T.to_string(index=False))
