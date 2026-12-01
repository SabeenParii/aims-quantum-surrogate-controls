"""Figures for the manuscript (descriptive; all numbers from results/)."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
os.makedirs('figures', exist_ok=True)
D = np.load('runs/data.npz')
t = D['t']
NAMES = ['X: stage I-II', 'B: stage III', 'C: stage IV', 'R: recovered', 'E: cardiotoxicity']

# Figure 1: data and splits
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
fig, ax = plt.subplots(2, 5, figsize=(12, 5.2), sharex=True)
for row, (kind, spans) in enumerate((('INT', [((0.40, 0.60), 'test'), ((0.20, 0.30), 'val')]),
                                     ('EXT', [((0.80, 1.00), 'test'), ((0.70, 0.80), 'val')]))):
    for j in range(5):
        a = ax[row, j]
        for (lo, hi), lab in spans:
            a.axvspan(lo * 100, hi * 100, color='#cfcfcf' if lab == 'test' else '#ececec', lw=0)
        for k in range(5):
            a.plot(t, D[f's0.3_{2000 + k}'][:, j], color='#e08a6b', lw=0.7, alpha=0.75)
            a.plot(t, D[f's0.1_{1000 + k}'][:, j], color='#4f86d6', lw=0.7, alpha=0.75)
        a.plot(t, D['det_0'][:, j], color='k', lw=1.4)
        a.tick_params(labelsize=9)
        if row == 0:
            a.set_title(NAMES[j], fontsize=10, pad=16)
        if row == 1:
            a.set_xlabel('time', fontsize=10)
        if j == 0:
            a.set_ylabel(f'{kind} split', fontsize=10)
        a.set_yscale('log')
h = [Line2D([], [], color='k', lw=1.6, label='deterministic'),
     Line2D([], [], color='#4f86d6', lw=1.6, label='$\\sigma$ = 0.1 (5 paths)'),
     Line2D([], [], color='#e08a6b', lw=1.6, label='$\\sigma$ = 0.3 (5 paths)'),
     Patch(color='#cfcfcf', label='test window'), Patch(color='#ececec', label='validation window')]
fig.supylabel('individuals, model units (log scale)', fontsize=10)
fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig('figures/fig1_data_splits.pdf')
fig.savefig('figures/fig1_data_splits.png', dpi=300)

# Figure 2: prespecified contrasts
C = pd.read_csv('results/contrasts.csv')
lab = {'det': 'deterministic', 's0.1': '$\\sigma$ = 0.1', 's0.3': '$\\sigma$ = 0.3'}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
cols = {'Q - TR': '#1b6ca8', 'Q - D': '#c0392b', 'Q - Q0': '#7d7d7d'}
mk = {'Q - TR': 'o', 'Q - D': 's', 'Q - Q0': '^'}
for a, kind in zip(axs, ('INT', 'EXT')):
    sub = C[C.split == kind]
    y = 0
    ticks, tl = [], []
    for scen in ('det', 's0.1', 's0.3'):
        for con in ('Q - TR', 'Q - D', 'Q - Q0'):
            r = sub[(sub.scenario == scen) & (sub.contrast == con)].iloc[0]
            a.plot([r.ci_lo, r.ci_hi], [y, y], color=cols[con], lw=1.6)
            a.plot(r['diff'], y, mk[con], color=cols[con], ms=5)
            ticks.append(y)
            tl.append(f'{lab[scen]}: {con}')
            y -= 1
        y -= 0.6
    a.axvline(0, color='k', lw=0.7)
    a.axvspan(-0.01, 0.01, color='#cccccc', lw=0)
    a.set_title('interpolation (INT)' if kind == 'INT' else 'extrapolation (EXT)')
    a.set_xlabel('difference in macro test NRMSE (positive: Q higher error)')
    a.set_yticks(ticks)
    a.set_yticklabels(tl, fontsize=7)
fig.tight_layout()
fig.savefig('figures/fig2_contrasts.pdf')
fig.savefig('figures/fig2_contrasts.png', dpi=300)

# Figure 3: per-compartment test NRMSE, INT split
R = pd.read_csv('results/all_runs.csv')
fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), sharey=False)
for a, scen in zip(axs, ('det', 's0.1', 's0.3')):
    sub = R[(R.dataset == scen) & (R.kind == 'INT')]
    w = 0.2
    for i, m in enumerate(('Q', 'Q0', 'TR', 'D')):
        v = [sub[sub.model == m][f'test_nrmse_{n}'] for n in 'XBCRE']
        a.bar(np.arange(5) + (i - 1.5) * w, [x.mean() for x in v], w,
              yerr=[x.std() for x in v], capsize=1.5, label=m, error_kw=dict(lw=0.6))
    a.set_xticks(range(5))
    a.set_xticklabels(list('XBCRE'))
    a.set_title(lab[scen] + ' (INT)')
    a.set_ylabel('test NRMSE')
axs[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig('figures/fig3_compartments.pdf')
fig.savefig('figures/fig3_compartments.png', dpi=300)
print('ok')
