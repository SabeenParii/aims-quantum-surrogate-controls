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
fig, ax = plt.subplots(2, 5, figsize=(8.0, 4.8), sharex=True)
for row, (kind, spans) in enumerate((('INT', [((0.40, 0.60), 'test'), ((0.20, 0.30), 'val')]),
                                     ('EXT', [((0.80, 1.00), 'test'), ((0.70, 0.80), 'val')]))):
    for j in range(5):
        a = ax[row, j]
        for (lo, hi), lab in spans:
            a.axvspan(lo * 100, hi * 100, color='#cfcfcf' if lab == 'test' else '#ececec', lw=0)
        for k in range(5):
            a.plot(t, D[f's0.3_{2000 + k}'][:, j], color='#E69F00', lw=0.8, ls=(0, (4, 2)), alpha=0.6, zorder=1)
            a.plot(t, D[f's0.1_{1000 + k}'][:, j], color='#0072B2', lw=0.9, alpha=0.9, zorder=2)
        a.plot(t, D['det_0'][:, j], color='k', lw=1.4)
        a.tick_params(labelsize=9, pad=1.5)
        if row == 0:
            a.set_title(NAMES[j].replace(': ', ':\n'), fontsize=9.5, pad=6)
        if row == 1:
            a.set_xlabel('time', fontsize=10)
        if j == 4:
            a.yaxis.set_label_position('right')
            a.set_ylabel(f'{kind} split', fontsize=10, rotation=270, labelpad=14)
        a.set_yscale('log')
h = [Line2D([], [], color='k', lw=1.6, label='deterministic'),
     Line2D([], [], color='#0072B2', lw=1.6, label='$\\sigma$ = 0.1 (5 paths), solid'),
     Line2D([], [], color='#E69F00', lw=1.6, ls=(0, (4, 2)), label='$\\sigma$ = 0.3 (5 paths), dashed'),
     Patch(color='#cfcfcf', label='test window'), Patch(color='#ececec', label='validation window'), Patch(facecolor='white', edgecolor='#999999', label='training region')]
fig.supylabel('individuals, model units (log scale)', fontsize=10)
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=0.4)
fig.savefig('figures/fig1_data_splits.pdf')
fig.savefig('figures/fig1_data_splits.png', dpi=300)

# Figure 2: prespecified contrasts of Q and amendment contrasts of QF
C = pd.concat([pd.read_csv('results/contrasts.csv'), pd.read_csv('results_amend1/contrasts.csv')], ignore_index=True)
_R6 = pd.read_csv('results_review6_inference.csv'); _R6 = _R6[_R6.paths == 5]
INV = {(r.scenario, r.split, r.contrast): r.p_inv_holm for r in _R6.itertuples()}
lab = {'det': 'deterministic', 's0.1': '$\\sigma$ = 0.1', 's0.3': '$\\sigma$ = 0.3'}
CONS = ('Q - TR', 'Q - D', 'Q - Q0', 'QF - TR', 'QF - D', 'QF - QF0')
cols = {'TR': '#1b6ca8', 'D': '#c0392b', 'Q0': '#7d7d7d', 'QF0': '#7d7d7d'}
mk = {'Q': 'o', 'QF': 's'}
fig, axs = plt.subplots(1, 2, figsize=(6.4, 6.2), sharey=True)
for a, kind in zip(axs, ('INT', 'EXT')):
    sub = C[C.split == kind]
    y = 0
    ticks, tl = [], []
    for scen in ('det', 's0.1', 's0.3'):
        for con in CONS:
            r = sub[(sub.scenario == scen) & (sub.contrast == con)].iloc[0]
            m, ref = con.split(' - ')
            c = cols[ref]
            prot = (r.ci_lo > 0 or r.ci_hi < 0)
            adj = INV[(r.scenario, r.split, r.contrast)] < 0.05
            a.plot([r.ci_lo, r.ci_hi], [y, y], color=c, lw=1.4)
            a.plot(r['diff'], y, mk[m], ms=5, mec=c, mew=1.2, mfc=c if prot else 'white')
            if prot and not adj:
                a.plot(r['diff'], y, mk[m], ms=15, mec='k', mew=2.4, mfc='none')
            ticks.append(y)
            tl.append(f'{lab[scen]}: {m} \u2212 {ref}' + (' (amend.)' if m == 'QF' else ''))
            y -= 1
        y -= 0.8
    a.axvline(0, color='k', lw=0.7)
    if kind == 'INT':
        a.axvspan(-0.01, 0.01, color='#dddddd', lw=0)
    a.set_title('(a) interpolation (INT)' if kind == 'INT' else '(b) extrapolation (EXT)')
    a.set_xlabel('difference in macro test NRMSE\n(positive: circuit has higher error)', fontsize=8.5)
    a.set_yticks(ticks)
    a.set_yticklabels(tl, fontsize=8.5)
h = [Line2D([], [], marker='o', ls='', color='k', mfc='k', label='Q, difference (interval)'),
     Line2D([], [], marker='o', ls='', color='k', mfc='white', label='Q, inconclusive'),
     Line2D([], [], marker='s', ls='', color='k', mfc='k', label='QF, difference (interval)'),
     Line2D([], [], marker='s', ls='', color='k', mfc='white', label='QF, inconclusive')]
h.append(Line2D([], [], marker='o', ls='', color='k', mfc='none', ms=15, mew=2.4, label='thick ring: difference by interval, inconclusive after Holm'))
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig('figures/fig2_contrasts.pdf', bbox_inches='tight')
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
