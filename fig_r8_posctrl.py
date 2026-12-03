"""Figure for the positive control: forced trajectory and the fits of Q, Q0, D and TRW (seed 0, extrapolation split), with the
weights selected on the validation window (top row, experiment.train) and by the training loss (bottom row, exp_r9_trainsel.train_ts).
Retrains the eight seed-0 runs, keeps the predictions, and checks that the stored test NRMSE is reproduced."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import experiment as X
import hqnn

_init = hqnn.init_feature_params
_train_feats = X.feats
Y = np.load('runs_osc/data.npy'); tau = X.TGRID / X.T
PRED = {}


def run(model, wide=False):
    hqnn.init_feature_params = (lambda m, rng: np.concatenate([np.ones(15), rng.uniform(0, 6 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
                                if m == 'TR' else _init(m, rng)) if wide else _init
    cap = {}
    orig = hqnn.head_forward
    r = X.train(model, Y, 'EXT', 0)
    p = np.array(r['feature_params'])
    return r


# experiment.train does not return the head weights, so the predictions are recomputed by a copy of train that keeps them
import types, inspect
src = inspect.getsource(X.train).replace("    out['feature_params'] = params[0].tolist()\n", "    out['feature_params'] = params[0].tolist()\n    f, _ = feats(model, tau, params[0]); yh = hqnn.head_forward(f, params[1:])[0]\n    out['pred'] = (mn + (yh - 0.05) / 0.90 * rg).tolist()\n")
ns = dict(X.__dict__); exec(src, ns); trainp = ns['train']
old = "        fv, _ = feats(model, tau[va], params[0])\n        vl = np.mean((hqnn.head_forward(fv, params[1:])[0] - Yn[va]) ** 2)\n"
new = ("        fv, _ = feats(model, t_all, params[0])\n        yv = hqnn.head_forward(fv, params[1:])[0]\n"
       "        vl = float(np.mean((yv[:n] - Yn[tr]) ** 2) + 10.0 * np.mean((yv[n] - Yn[0]) ** 2))\n")
assert src.count(old) == 1
ns2 = dict(X.__dict__); exec(src.replace(old, new), ns2); trainp_ts = ns2['train']
RES = {}
for sel, tf, refs in (('validation', trainp, ('runs_osc/osc_0_EXT_Q_0.json', 'runs_osc/osc_0_EXT_Q0_0.json', 'runs_osc/osc_0_EXT_D_0.json', 'runs_trw/osc_0_EXT_TRW_0.json')),
                      ('training loss', trainp_ts, tuple(f'runs_trainsel/osc_0_EXT_{m}_0.json' for m in ('Q', 'Q0', 'D', 'TRW')))):
    res = {}
    for (name, model, wide), ref in zip((('Q', 'Q', False), ('Q0', 'Q0', False), ('D', 'D', False), ('TRW', 'TR', True)), refs):
        hqnn.init_feature_params = (lambda m, rng: np.concatenate([np.ones(15), rng.uniform(0, 6 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
                                    if m == 'TR' else _init(m, rng)) if wide else _init
        ns['hqnn'].init_feature_params = ns2['hqnn'].init_feature_params = hqnn.init_feature_params
        r = tf(model, Y, 'EXT', 0)
        stored = json.load(open(ref))['test_macro_nrmse']
        assert abs(r['test_macro_nrmse'] - stored) < 1e-8, (sel, name, r['test_macro_nrmse'], stored)
        res[name] = np.array(r['pred'])
    RES[sel] = res
np.savez('figures/fig3_predictions.npz', **{f'{k}_{m}': v for k, d in RES.items() for m, v in d.items()})
hqnn.init_feature_params = _init
plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.9), sharex=True)
col = {'Q': '#7b3294', 'Q0': '#7d7d7d', 'D': '#c0392b', 'TRW': '#1b6ca8'}
sty = {'Q': '-', 'Q0': ':', 'D': '--', 'TRW': '-.'}
mk = {'Q': 'o', 'Q0': 's', 'D': '^', 'TRW': 'D'}
for row, sel in enumerate(('validation', 'training loss')):
    for a, k, nm in zip(axs[row], (0, 4), ('$X$', '$E$')):
        a.axvspan(0.7, 0.8, color='#ececec', lw=0); a.axvspan(0.8, 1.0, color='#cfcfcf', lw=0)
        a.plot(tau, Y[:, k], 'k', lw=1.6, label='trajectory')
        for m in ('Q', 'Q0', 'D', 'TRW'):
            a.plot(tau, RES[sel][m][:, k], color=col[m], lw=1.1, ls=sty[m], marker=mk[m], markevery=64, ms=3.5, label=m)
        a.set_title(f"({'abcd'[2 * row + (k == 4)]}) {nm}, selection by {'validation error' if row == 0 else 'training loss'}", fontsize=8.5)
        if row == 1:
            a.set_xlabel('normalized time $s$')
    axs[row][0].set_ylabel('individuals')
h, l = axs[0][0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig('figures/fig3_posctrl.pdf', bbox_inches='tight'); fig.savefig('figures/fig3_posctrl.png', dpi=200, bbox_inches='tight')
print('ok')
