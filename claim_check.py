"""Recompute every number claimed in the abstract and conclusion from the result tables; writes claim_table.csv."""
import pandas as pd
C = pd.read_csv('results/contrasts.csv'); F = pd.read_csv('results_amend1/contrasts.csv')
L = pd.concat([pd.read_csv('results/levels.csv'), pd.read_csv('results_amend1/levels.csv')])
sig = lambda r: r.ci_lo > 0 and r.p_holm < 0.05
g = lambda T, sc, sp, c: T[(T.scenario == sc) & (T.split == sp) & (T.contrast == c)].iloc[0]
S = [(sc, sp) for sc in ('det', 's0.1', 's0.3') for sp in ('INT', 'EXT')]
rows = []
def add(where, claim, value, criterion, ok): rows.append(dict(where=where, claim=claim, value=value, criterion=criterion, holds=bool(ok)))
ben = [g(C, *s, 'Q - TR').ci_hi < 0 and g(C, *s, 'Q - D').ci_hi < 0 for s in S]
add('abstract, conclusion', 'benefit criterion met in none of six settings', sum(ben), 'Q-TR and Q-D 95% CI below 0 after Holm', sum(ben) == 0)
for c, v in (('Q - TR', .021), ('Q - D', .035), ('Q - Q0', .032)):
    r = g(C, 'det', 'INT', c); add('abstract', f'det INT {c} = {v}', round(r['diff'], 4), '95% CI excludes 0 and Holm p<.05', sig(r) and round(r['diff'], 3) == v)
r = g(C, 'det', 'EXT', 'Q - D'); add('abstract', 'det EXT Q-D = 0.343', round(r['diff'], 4), 'difference', sig(r) and round(r['diff'], 3) == .343)
noisy = C[C.scenario != 'det']; inc = (noisy.verdict == 'inconclusive').sum()
add('abstract', 'noisy data: most contrasts inconclusive', f'{inc}/{len(noisy)}', 'verdict inconclusive', inc > len(noisy) / 2)
eq = pd.concat([C, F]).verdict.str.contains('equivalent').sum()
add('abstract', 'no contrast equivalent within 0.01', eq, '90% CI within +-0.01', eq == 0)
for sc, sp in (('det', 'INT'), ('det', 'EXT'), ('s0.1', 'INT')):
    for c in ('QF - TR', 'QF - D'):
        r = g(F, sc, sp, c); add('abstract, conclusion', f'{sc} {sp} {c} higher', round(r['diff'], 4), 'difference after Holm', sig(r))
md = F[F.contrast == 'QF - D']['diff']
add('abstract', 'QF never lower mean error than D', round(md.min(), 4), 'all QF-D mean differences > 0', (md > 0).all())
for c in ('Q - D', 'QF - D'):
    T = C if c == 'Q - D' else F
    for sp in ('INT', 'EXT'):
        r = g(T, 'det', sp, c); add('conclusion', f'det {sp} {c}: circuit higher than dense', round(r['diff'], 4), 'difference after Holm', sig(r))
add('abstract', 'runs: 480 main + 240 amendment', int(L[L.model.isin(['Q','Q0','TR','D'])].runs.sum()), 'count', L[L.model.isin(['Q','Q0','TR','D'])].runs.sum() == 480 and L[L.model.isin(['QF','QF0'])].runs.sum() == 240)
T = pd.DataFrame(rows); T.to_csv('claim_table.csv', index=False); print(T.to_string(index=False)); print('ALL HOLD' if T.holds.all() else 'FAILURES')
