"""Check 1 of posthoc_r9_plan.txt: amplification constant A(s) of feature spans by linear programming."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import linprog
import experiment as E
import fastq
import hqnn

s_all = E.TGRID / E.T
tr, va, te = E.split('EXT')
S = np.r_[s_all[tr], 0.8, 1.0]


def fmat(model, p, s):
    if model in ('Q', 'Q0'):
        f, _ = fastq.feats_grad(s, p, None, model == 'Q')
    else:
        f, _ = hqnn.features(model, s, p)
    return np.column_stack([np.ones_like(s), f])


TOLS = (1e-6, 1e-9, 1e-12)


def amp(Phi_tr, phi_s, tol=1e-9):
    """Added after the first run, in which the solver failed for nearly collinear spans (D, TR, degree 15): the span is
    reduced to its numerical rank by an SVD of the training matrix (singular values above tol times the largest), and the
    LP is solved in the orthonormal coordinates. Results are reported for three tolerances."""
    U, sv, Vt = np.linalg.svd(Phi_tr, full_matrices=False)
    k = int((sv > tol * sv[0]).sum()); Uk = U[:, :k]; g = phi_s @ Vt[:k].T / sv[:k]
    out = 0.0
    for sign in (1, -1):
        r = linprog(-sign * g, A_ub=np.vstack([Uk, -Uk]), b_ub=np.ones(2 * len(Uk)), bounds=[(None, None)] * k, method='highs')
        out = max(out, -r.fun if r.status == 0 else np.inf)
    return out, k


def amps(P, phi08, phi1):
    d = {}
    for t in TOLS:
        a08, k = amp(P, phi08, t); a1, _ = amp(P, phi1, t)
        d[f'A08_{t:g}'] = a08; d[f'A1_{t:g}'] = a1; d[f'rank_{t:g}'] = k
    return d


rows = []
gens = dict(zip(('Q', 'Q0', 'TR', 'D'), [np.random.default_rng(g) for g in np.random.SeedSequence(20261207).spawn(4)]))
for model, rng in gens.items():
    for k in range(100):
        p = hqnn.init_feature_params(model, rng)
        Phi = fmat(model, p, S); P = Phi[:len(tr)]
        rows.append(dict(features='random', model=model, draw=k, **amps(P, Phi[-2], Phi[-1])))
    for seed in range(10):
        p = np.array(json.load(open(f'runs/det_0_EXT_{model}_{seed}.json'))['feature_params'])
        Phi = fmat(model, p, S); P = Phi[:len(tr)]
        rows.append(dict(features='trained', model=model, draw=seed, **amps(P, Phi[-2], Phi[-1])))
for name, d in (('trig degree 15', 15), ('trig degree 3', 3)):
    B = lambda s: np.column_stack([np.ones_like(s)] + [g(k * np.pi * s) for k in range(1, d + 1) for g in (np.cos, np.sin)])
    Phi = B(S); rows.append(dict(features='reference', model=name, draw=0, **amps(Phi[:len(tr)], Phi[-2], Phi[-1])))
Phi = np.column_stack([np.ones_like(S), S]); rows.append(dict(features='reference', model='line in s', draw=0, **amps(Phi[:len(tr)], Phi[-2], Phi[-1])))
D = pd.DataFrame(rows); D.to_csv('results_r9_amplify_all.csv', index=False)
agg = {}
for t in TOLS:
    agg[f'A1_median_{t:g}'] = (f'A1_{t:g}', 'median'); agg[f'A1_q10_{t:g}'] = (f'A1_{t:g}', lambda x: x.quantile(.1)); agg[f'A1_q90_{t:g}'] = (f'A1_{t:g}', lambda x: x.quantile(.9))
    agg[f'A08_median_{t:g}'] = (f'A08_{t:g}', 'median'); agg[f'rank_median_{t:g}'] = (f'rank_{t:g}', 'median')
T = D.groupby(['features', 'model']).agg(**agg).reset_index()
T.to_csv('results_r9_amplify.csv', index=False); pd.set_option('display.width', 200); print(T.to_string(index=False))
