"""Items 1-3 of posthoc_r18_plan.txt. Usage: python analysis_r18.py [1] [2] [3]"""
import glob, json, os, sys
import numpy as np
import pandas as pd
import analysis as A
import experiment as X

FAM = [('Q', 'TR'), ('Q', 'D'), ('Q', 'Q0')], [('QF', 'TR'), ('QF', 'D'), ('QF', 'QF0')]


def contrast_nan(df, scen, kind, a, b, rng):
    """analysis.contrast with missing cells: replicates whose resampled cells are all missing are dropped (counted)."""
    d = df[(df.dataset == scen) & (df.kind == kind)]
    pa = d[d.model == a].set_index(['path', 'seed']).test_macro_nrmse
    pb = d[d.model == b].set_index(['path', 'seed']).test_macro_nrmse
    j = pa.index.intersection(pb.index)
    M = (pa.loc[j] - pb.loc[j]).unstack('seed').reindex(index=sorted(d.path.unique()), columns=range(5)).values
    est = float(np.nanmean(M))
    P, S = M.shape
    draws = np.empty(A.B)
    with np.errstate(all='ignore'):
        import warnings
        warnings.simplefilter('ignore')
        for i in range(A.B):
            pi = rng.integers(0, P, P); si = rng.integers(0, S, S)
            draws[i] = np.nanmean(M[np.ix_(pi, si)])
    ok = draws[~np.isnan(draws)]
    lo, hi = np.percentile(ok, [2.5, 97.5]); lo90, hi90 = np.percentile(ok, [5, 95])
    return dict(scenario=scen, split=kind, contrast=f'{a} - {b}', diff=est, ci_lo=lo, ci_hi=hi, ci90_lo=lo90, ci90_hi=hi90,
                p=A.boot_p(ok, est), n_paths=P, n_seeds=S, n_cells=int(np.isfinite(M).sum()), dropped_replicates=int(A.B - len(ok)))


def fams(df, rng):
    rows = []
    for scen in ('s0.1', 's0.3'):
        for kind in ('INT', 'EXT'):
            for fam in FAM:
                rs = [contrast_nan(df, scen, kind, a, b, rng) for a, b in fam]
                for r, ph in zip(rs, A.holm([r['p'] for r in rs])):
                    r['p_holm'] = ph
                    r['interval_verdict'] = 'higher' if r['ci_lo'] > 0 else 'lower' if r['ci_hi'] < 0 else 'inconclusive'
                    r['holm_verdict'] = r['interval_verdict'] if ph < 0.05 else 'inconclusive'
                rows += rs
    return pd.DataFrame(rows)


def levels(df):
    return (df.groupby(['dataset', 'kind', 'model'])
            .agg(runs=('seed', 'size'), test_nrmse=('test_macro_nrmse', 'mean'), train_r2=('train_macro_r2', 'mean'),
                 neg_train_r2=('train_macro_r2', lambda x: int((x < 0).sum())), best_epoch=('best_epoch', 'median'))
            .reset_index())


if __name__ == '__main__':
    items = sys.argv[1:] or ['1', '2', '3']
    if '1' in items:
        df = A.load('runs_noisysel')
        assert len(df) == 600, len(df)
        C = fams(df, np.random.default_rng(np.random.SeedSequence(20261218)))
        C.to_csv('results_r18_noisysel.csv', index=False); levels(df).to_csv('results_r18_noisysel_levels.csv', index=False)
        print(C[['scenario', 'split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'holm_verdict']].round(4).to_string())
        print(levels(df).round(4).to_string())
    if '2' in items:
        df = A.load('runs')
        df = df[df.dataset != 'det']
        before = levels(df)
        keep = df[df.train_macro_r2 >= 0]
        C = fams(keep, np.random.default_rng(np.random.SeedSequence(20261218)))
        C.to_csv('results_r18_noconst.csv', index=False)
        print('removed runs per model:', (df.train_macro_r2 < 0).groupby(df.model).sum().to_dict())
        print(C[['scenario', 'split', 'contrast', 'diff', 'ci_lo', 'ci_hi', 'p_holm', 'holm_verdict', 'n_cells']].round(4).to_string())
    if '3' in items:
        rows = []
        for f in sorted(glob.glob('runs/det_0_*.json')):
            r = json.load(open(f))
            m = r['model']
            if m not in ('Q', 'Q0', 'QF', 'QF0'):
                continue
            period = 2.0 if m in ('Q', 'Q0') else 80.0
            n = 4096
            tau = np.arange(n) * period / n
            F, _ = X.feats(m, tau, np.asarray(r['feature_params']))
            F = np.asarray(F)
            if F.shape[0] != n:
                F = F.T
            c = np.fft.rfft(F - F.mean(0), axis=0) / n
            w = 2 * np.pi * np.arange(c.shape[0]) / period   # angular frequency in s
            e = np.abs(c) ** 2
            tot = e.sum(0)
            top = np.max(np.where(e > 1e-30, w[:, None], 0), axis=0) if True else None
            for j in range(F.shape[1]):
                if tot[j] <= 0:
                    continue
                rows.append(dict(model=m, split=r['kind'], seed=r['seed'], feature=j,
                                 share_above_3pi=float(e[w > 3 * np.pi + 1e-9, j].sum() / tot[j]),
                                 share_above_5pi=float(e[w > 5 * np.pi + 1e-9, j].sum() / tot[j])))
        S = pd.DataFrame(rows)
        S.to_csv('results_r18_spectrum.csv', index=False)
        print(S.groupby(['model', 'split'])[['share_above_3pi', 'share_above_5pi']].agg(['mean', 'min', 'max']).round(4).to_string())
