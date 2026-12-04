"""Post hoc (r17): re-run deterministic EXT runs of Q, QF, TR and D with the stored training routine,
check that the re-run reproduces the stored test NRMSE, and save predictions on the full grid."""
import inspect, json, sys
import numpy as np
import experiment as E
import hqnn

src = inspect.getsource(E.train).replace("out['feature_params'] = params[0].tolist()",
      "out['feature_params'] = params[0].tolist()\n    out['_params'] = params")
ns = dict(E.__dict__); exec(src, ns); train = ns['train']
seed = int(sys.argv[1]); models = sys.argv[2].split(',')
Y = E.deterministic(); tau = E.TGRID / E.T
tr, va, te = E.split('EXT')
mn = Y[tr].min(0); rg = np.maximum(Y[tr].max(0) - mn, 1e-12)
for m in models:
    r = train(m, Y, 'EXT', seed)
    P = r.pop('_params')
    f, _ = E.feats(m, tau, P[0])
    yh = hqnn.head_forward(f, P[1:])[0]
    pred = mn + (yh - 0.05) / 0.90 * rg
    ref = json.load(open(f'runs/det_0_EXT_{m}_{seed}.json'))
    print(m, seed, r['test_macro_nrmse'], ref['test_macro_nrmse'], flush=True)
    json.dump(dict(model=m, seed=seed, rerun=r['test_macro_nrmse'], stored=ref['test_macro_nrmse'],
                   pred=pred.tolist()), open(f'runs_curves/r17_{m}_{seed}.json', 'w'))
