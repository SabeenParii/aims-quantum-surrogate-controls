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
fig, ax = plt.subplots(2, 5, figsize=(11, 4.2), sharex=True)
for row, (kind, spans) in enumerate((('INT', [((0.40, 0.60), 'test'), ((0.20, 0.30), 'val')]),
                                     ('EXT', [((0.80, 1.00), 'test'), ((0.70, 0.80), 'val')]))):
    for j in range(5):
        a = ax[row, j]
        for (lo, hi), lab in spans:
            a.axvspan(lo * 100, hi * 100, color='#d9d9d9' if lab == 'test' else '#f0f0f0', lw=0)
        for k in range(5):
            a.plot(t, D[f's0.3_{2000 + k}'][:, j], color='#e08a6b', lw=0.6, alpha=0.7)
            a.plot(t, D[f's0.1_{1000 + k}'][:, j], color='#6b9ae0', lw=0.6, alpha=0.7)
        a.plot(t, D['det_0'][:, j], color='k', lw=1.2)
        if row == 0:
            a.set_title(NAMES[j], fontsize=8, pad=14)
        if row == 1:
            a.set_xlabel('time')
        if j == 0:
            a.set_ylabel(f'{kind} split\ncount')
        a.ticklabel_format(axis='y', style='sci', scilimits=(0, 3))
fig.text(0.5, 0.005, 'black: deterministic; blue: SDE $\\sigma$ = 0.1 (5 paths); orange: $\\sigma$ = 0.3 (5 paths); '
         'dark band: test window; light band: validation window', ha='center', fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig('figures/fig1_data_splits.pdf')
fig.savefig('figures/fig1_data_splits.png', dpi=300)

# Figure 2: prespecified contrasts
C = pd.read_csv('results/contrasts.csv')
lab = {'det': 'deterministic', 's0.1': 'SDE, $\\sigma$ = 0.1', 's0.3': 'SDE, $\\sigma$ = 0.3'}
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
cols = {'Q - TR': '#1b6ca8', 'Q - D': '#c0392b', 'Q - Q0': '#7d7d7d'}
for a, kind in zip(axs, ('INT', 'EXT')):
    sub = C[C.split == kind]
    y = 0
    ticks, tl = [], []
    for scen in ('det', 's0.1', 's0.3'):
        for con in ('Q - TR', 'Q - D', 'Q - Q0'):
            r = sub[(sub.scenario == scen) & (sub.contrast == con)].iloc[0]
            a.plot([r.ci_lo, r.ci_hi], [y, y], color=cols[con], lw=1.6)
            a.plot(r['diff'], y, 'o', color=cols[con], ms=4)
            ticks.append(y)
            tl.append(f'{lab[scen]}: {con}')
            y -= 1
        y -= 0.6
    a.axvline(0, color='k', lw=0.7)
    a.axvspan(-0.01, 0.01, color='#cccccc', lw=0)
    a.set_title('interpolation (INT)' if kind == 'INT' else 'extrapolation (EXT)')
    a.set_xlabel('difference in macro test NRMSE (positive: Q worse)')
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
