"""Figure for the positive control: forced trajectory and the fits of Q, Q0, D and TRW (seed 0, extrapolation split).
Retrains the four seed-0 runs with experiment.train, keeps the predictions, and checks that the stored test NRMSE is reproduced."""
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
res = {}
for name, model, wide, ref in (('Q', 'Q', False, 'runs_osc/osc_0_EXT_Q_0.json'), ('Q0', 'Q0', False, 'runs_osc/osc_0_EXT_Q0_0.json'),
                               ('D', 'D', False, 'runs_osc/osc_0_EXT_D_0.json'), ('TRW', 'TR', True, 'runs_trw/osc_0_EXT_TRW_0.json')):
    hqnn.init_feature_params = (lambda m, rng: np.concatenate([np.ones(15), rng.uniform(0, 6 * np.pi, 15), rng.uniform(0, 2 * np.pi, 15)])
                                if m == 'TR' else _init(m, rng)) if wide else _init
    r = trainp(model, Y, 'EXT', 0)
    stored = json.load(open(ref))['test_macro_nrmse']
    assert abs(r['test_macro_nrmse'] - stored) < 1e-8, (name, r['test_macro_nrmse'], stored)
    res[name] = np.array(r['pred'])
hqnn.init_feature_params = _init
plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'mathtext.fontset': 'dejavuserif', 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.6))
col = {'Q': '#7b3294', 'Q0': '#7d7d7d', 'D': '#c0392b', 'TRW': '#1b6ca8'}
sty = {'Q': '-', 'Q0': ':', 'D': '--', 'TRW': '-.'}
mk = {'Q': 'o', 'Q0': 's', 'D': '^', 'TRW': 'D'}
for a, k, nm in zip(axs, (0, 4), ('$X$', '$E$')):
    a.axvspan(0.7, 0.8, color='#ececec', lw=0); a.axvspan(0.8, 1.0, color='#cfcfcf', lw=0)
    a.plot(tau, Y[:, k], 'k', lw=1.6, label='trajectory')
    for m in ('Q', 'Q0', 'D', 'TRW'):
        a.plot(tau, res[m][:, k], color=col[m], lw=1.1, ls=sty[m], marker=mk[m], markevery=64, ms=3.5, label=m)
    a.set_xlabel('normalized time $s$'); a.set_title(nm)
axs[0].set_ylabel('individuals')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig('figures/fig3_posctrl.pdf', bbox_inches='tight'); fig.savefig('figures/fig3_posctrl.png', dpi=200, bbox_inches='tight')
print('ok')
