"""Analysis fixed in protocol.txt: contrasts Q-TR, Q-D, Q-Q0 in macro test NRMSE per scenario."""
import glob
import json
import os

import numpy as np
import pandas as pd

B = 10000
MARGIN = 0.01
CONTRASTS = [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')]


def load(folder='runs'):
    rows = []
    for f in glob.glob(os.path.join(folder, '*.json')):
        r = json.load(open(f))
        rows.append({k: v for k, v in r.items() if not isinstance(v, list)} | {
            'test_nrmse_' + n: v for n, v in zip('XBCRE', r['test_nrmse'])})
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def boot_p(draws, est):
    """Two-sided bootstrap p obtained by inverting the percentile interval (sixth review): a 95% percentile interval
    excludes zero exactly when p < 0.05. The earlier centred p is boot_p_centred."""
    B = len(draws)
    return float(min(1.0, 2 * min((np.sum(draws <= 0) + 1) / (B + 1), (np.sum(draws >= 0) + 1) / (B + 1))))


def boot_p_centred(draws, est):
    """Two-sided bootstrap p for H0: difference = 0 (share of centred draws at least as extreme)."""
    c = draws - draws.mean()
    return float(max((np.sum(np.abs(c) >= abs(est)) + 1) / (len(draws) + 1), 1 / (len(draws) + 1)))


def contrast(df, scen, kind, a, b, rng):
    d = df[(df.dataset == scen) & (df.kind == kind)]
    pa = d[d.model == a].set_index(['path', 'seed']).test_macro_nrmse
    pb = d[d.model == b].set_index(['path', 'seed']).test_macro_nrmse
    j = pa.index.intersection(pb.index)
    diff = (pa.loc[j] - pb.loc[j]).unstack('seed')  # paths x seeds
    M = diff.values
    est = float(np.nanmean(M))
    P, S = M.shape
    draws = np.empty(B)
    for i in range(B):
        pi = rng.integers(0, P, P) if P > 1 else np.zeros(1, int)
        si = rng.integers(0, S, S)
        draws[i] = np.nanmean(M[np.ix_(pi, si)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    lo90, hi90 = np.percentile(draws, [5, 95])
    seed_means = M.mean(0)
    return dict(scenario=scen, split=kind, contrast=f'{a} - {b}', diff=est, ci_lo=lo, ci_hi=hi, ci90_lo=lo90,
                ci90_hi=hi90, p=boot_p(draws, est), n_paths=P, n_seeds=S,
                share_runs_a_better=float(np.mean(M < 0)))


def run(folder='runs', out='results'):
    os.makedirs(out, exist_ok=True)
    df = load(folder)
    df.to_csv(os.path.join(out, 'all_runs.csv'), index=False)
    rng = np.random.default_rng(np.random.SeedSequence(2026))
    rows = []
    for scen in ('det', 's0.1', 's0.3'):
        for kind in ('INT', 'EXT'):
            rs = [contrast(df, scen, kind, a, b, rng) for a, b in CONTRASTS]
            for r, ph in zip(rs, holm([r['p'] for r in rs])):
                r['p_holm'] = ph
                diffv = 'difference' if (r['ci_lo'] > 0 or r['ci_hi'] < 0) else ''
                eq = 'equivalent' if (r['ci90_lo'] > -MARGIN and r['ci90_hi'] < MARGIN) else ''
                r['verdict'] = ', '.join(x for x in (diffv, eq) if x) or 'inconclusive'
            rows += rs
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(out, 'contrasts.csv'), index=False)
    lv = (df.groupby(['dataset', 'kind', 'model'])
          .agg(runs=('seed', 'size'), test_nrmse=('test_macro_nrmse', 'mean'), test_nrmse_sd=('test_macro_nrmse', 'std'),
               test_r2=('test_macro_r2', 'mean'), train_nrmse=('train_macro_nrmse', 'mean'),
               epochs=('epochs', 'mean'), seconds=('seconds', 'mean'), failed=('finite', lambda x: int((~x).sum())))
          .reset_index())
    lv.to_csv(os.path.join(out, 'levels.csv'), index=False)
    best = (df.loc[df.groupby(['dataset', 'path', 'kind', 'seed']).test_macro_nrmse.idxmin()]
            .groupby(['dataset', 'kind', 'model']).size().unstack(fill_value=0))
    best.to_csv(os.path.join(out, 'best_counts.csv'))
    return df, C, lv, best


if __name__ == '__main__':
    df, C, lv, best = run()
    pd.set_option('display.width', 200)
    print(lv.round(4).to_string(index=False))
    print(C.round(4).to_string(index=False))
    print(best)
