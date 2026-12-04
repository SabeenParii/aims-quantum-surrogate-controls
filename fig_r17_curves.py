"""Figure: predicted trajectories of compartment X on the deterministic extrapolation split (post hoc re-runs, r17)."""
import json
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import experiment as E
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9.5, 'pdf.fonttype': 42})
Y = E.deterministic(); s = E.TGRID / E.T
models = [('Q', 'Q (simplified circuit)'), ('QF', 'QF (published circuit)'), ('TR', 'TR (cosine layer)'), ('D', 'D (dense tanh layer)')]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.35), sharey=True)
for a, (m, title) in zip(axs, models):
    a.axvspan(0.7, 0.8, color='0.88', lw=0); a.axvspan(0.8, 1.0, color='0.75', lw=0)
    for seed in range(10):
        d = json.load(open(f'runs_curves/r17_{m}_{seed}.json'))
        assert abs(d['rerun'] - d['stored']) < 1e-9
        a.plot(s, np.array(d['pred'])[:, 0] / 1e3, color='C0', lw=0.7, alpha=0.75)
    a.plot(s, Y[:, 0] / 1e3, color='k', lw=1.6, ls='--')
    a.set_title(title); a.set_xlabel('normalized time $s$'); a.set_xlim(0, 1); a.set_xticks([0, 0.5, 1]); a.set_xticklabels(['0', '0.5', '1'])
axs[0].set_ylabel('$X$ (thousands)')
axs[0].set_ylim(0, 1.15 * Y[:, 0].max() / 1e3 + 20)
fig.tight_layout(pad=0.3)
fig.savefig('figures/fig4_curves.pdf')
fig.savefig('figures/fig4_curves.png', dpi=200)
print('ok', Y[:, 0].min(), Y[:, 0].max())
