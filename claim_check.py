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
P2 = pd.read_csv('results_review2_runs_contrasts.csv'); X = pd.read_csv('results_extra_contrasts.csv')
qd = pd.concat([P2[P2.contrast == 'Q - D'], X[(X.scenario == 'detalt') & (X.contrast == 'Q - D')]])
better = ((qd.verdict == 'difference') & (qd['diff'] < 0)).sum()
add('abstract, discussion, conclusion', 'post hoc checks did not change the result: Q never significantly lower error than D', f'{better} of {len(qd)} Q-D contrasts favor Q', 'zero', better == 0)
r = P2[(P2.family == 'LR selected') & (P2.split == 'EXT') & (P2.contrast == 'Q - D')].iloc[0]
add('results', 'LR chosen: Q-D det EXT 0.341 higher', round(r['diff'], 4), 'difference, rounds to 0.341', r.verdict == 'difference' and round(r['diff'], 3) == .341)
r = P2[(P2.family == 'PRED vs deterministic') & (P2.scenario == 's0.1') & (P2.split == 'EXT') & (P2.contrast == 'Q - D')].iloc[0]
add('results, discussion', 'deterministic target: Q-D s0.1 EXT 0.184 higher', round(r['diff'], 4), 'difference', r.verdict == 'difference' and round(r['diff'], 3) == .184)
r = P2[(P2.family == 'TRF') & (P2.scenario == 'det') & (P2.split == 'EXT') & (P2.contrast == 'Q - TRF')].iloc[0]
add('results, discussion', 'Q higher than TRF on det EXT by 0.230', round(r['diff'], 4), 'difference', r.verdict == 'difference' and round(r['diff'], 3) == .230)
r = P2[(P2.family == 'LIN') & (P2.split == 'EXT') & (P2.contrast == 'Q - D')].iloc[0]
add('results, conclusion', 'linear output: det EXT gap remained at 0.445', round(r['diff'], 4), 'difference, rounds to 0.445', r.verdict == 'difference' and round(r['diff'], 3) == .445)
SF = pd.read_csv('results_review3_signflip.csv')
rule = (SF.verdict == 'difference') & (SF.p_holm < 0.05)
agree = ((SF.p_signflip_holm < 0.05) == rule).all()
add('results', 'sign-flip test reproduced every deterministic verdict', int(((SF.p_signflip_holm < 0.05) == rule).sum()), f'agreement in all {len(SF)} contrasts', agree)
DD = pd.read_csv('results_review3_detectable.csv'); nz = DD[DD.scenario != 'det'].detectable_80
add('methods', 'noisy-data detectable difference 0.05 to 0.17', f'{nz.min():.3f} to {nz.max():.3f}', 'rounds to 0.05 and 0.17', round(nz.min(), 2) == .05 and round(nz.max(), 2) == .17)
FT = pd.read_csv('results_review4_fit.csv').set_index('basis')
v3, v15, vt, vl = FT.loc['trigonometric, degree 3', 'extrap'], FT.loc['trigonometric, degree 15', 'extrap'], FT.loc['15 tanh features (random, as initialized)', 'extrap'], FT.loc['linear in s', 'extrap']
add('discussion', 'fit check: trig degree 3 0.087, degree 15 0.94, tanh 0.007, linear 0.043', f'{v3:.4f}, {v15:.4f}, {vt:.4f}, {vl:.4f}', 'round to stated values',
    round(v3, 3) == .087 and round(v15, 2) == .94 and round(vt, 3) == .007 and round(vl, 3) == .043)
M4 = pd.read_csv('results_review4_macro4.csv').set_index(['dataset', 'kind'])
add('results', 'without E: det EXT Q 0.334, D 0.009', f"{M4.loc[('det','EXT'),'Q']:.4f}, {M4.loc[('det','EXT'),'D']:.4f}", 'round to 0.334 and 0.009',
    round(M4.loc[('det','EXT'),'Q'], 3) == .334 and round(M4.loc[('det','EXT'),'D'], 3) == .009)
ST = pd.read_csv('results_review4_stats.csv')
add('results', 'Monte Carlo SE of bootstrap p at most 0.005', round(ST.mc_se.max(), 4), '<= 0.005', ST.mc_se.max() <= 0.005)
P20 = pd.read_csv('results_paths20_contrasts.csv')
dif = P20[P20.verdict.str.contains('difference')]
add('abstract, results, discussion, conclusion', '20 paths: no contrast favored a circuit; every decided contrast had the circuit with the higher error',
    f'{len(dif)} differences, all positive: {(dif["diff"] > 0).all()}', 'no difference with negative sign', (dif['diff'] > 0).all())
add('results, limitations', '20 paths: detectable 0.034 to 0.156; none equivalent; 18 inconclusive',
    f"{P20.detectable_80.min():.4f} to {P20.detectable_80.max():.4f}; equivalent {P20.verdict.str.contains('equivalent').sum()}; inconclusive {(P20.verdict == 'inconclusive').sum()}",
    'round to 0.034 and 0.156; 0 equivalent; 18 inconclusive',
    round(P20.detectable_80.min(), 3) == .034 and round(P20.detectable_80.max(), 3) == .156 and not P20.verdict.str.contains('equivalent').any() and (P20.verdict == 'inconclusive').sum() == 18)
g = lambda sc, sp, c: P20[(P20.scenario == sc) & (P20.split == sp) & (P20.contrast == c)].iloc[0]
qd = g('s0.1', 'EXT', 'Q - D'); qq = g('s0.1', 'INT', 'QF - QF0')
qf = P20[(P20.scenario == 's0.1') & P20.contrast.isin(['QF - TR', 'QF - D'])]
add('results', '20 paths: Q higher than D at s0.1 EXT by 0.157; QF higher than TR and D at s0.1 by 0.104 to 0.162; QF higher than QF0 on INT by 0.073',
    f"{qd['diff']:.4f} ({qd.verdict}); {qf['diff'].min():.4f} to {qf['diff'].max():.4f}, all difference {qf.verdict.eq('difference').all()}; {qq['diff']:.4f} ({qq.verdict})",
    'round to stated values, each a difference',
    round(qd['diff'], 3) == .157 and qd.verdict == 'difference' and round(qf['diff'].min(), 3) == .104 and round(qf['diff'].max(), 3) == .162
    and qf.verdict.eq('difference').all() and len(qf) == 4 and round(qq['diff'], 3) == .073 and qq.verdict == 'difference')

# Fifth round: rules, stability, noE, moments, Pauli bound, published comparison
STB = pd.read_csv('results_review5_stability.csv')
dis = STB[STB.protocol_rule != STB.article_rule]
add('methods, abstract', 'the two rules differ in two of 36 contrasts: det EXT Q-Q0 and s0.3 EXT QF-QF0',
    '; '.join(f'{r.scenario} {r.split} {r.contrast} {r.protocol_rule}/{r.article_rule}' for r in dis.itertuples()), 'exactly these two',
    len(STB) == 36 and len(dis) == 2 and set(zip(dis.scenario, dis.split, dis.contrast)) == {('det', 'EXT', 'Q - Q0'), ('s0.3', 'EXT', 'QF - QF0')})
r = STB[(STB.scenario == 's0.3') & (STB.split == 'EXT') & (STB.contrast == 'QF - QF0')].iloc[0]
others = [r.article_rule, r.bonferroni, r.random_effects]
add('abstract, results, conclusion', 'entanglement lowered the error of QF only under the protocol rule, in one noisy setting; not under the article rule or three other methods',
    f'protocol {r.protocol_rule}; others {others}', 'protocol lower, other three inconclusive; no other lower verdict for an entanglement contrast',
    r.protocol_rule == 'lower' and all(o == 'inconclusive' for o in others)
    and not ((STB.contrast.isin(['Q - Q0', 'QF - QF0'])) & (STB[['protocol_rule', 'article_rule', 'bonferroni', 'random_effects']] == 'lower').any(axis=1)
             & ~((STB.scenario == 's0.3') & (STB.split == 'EXT') & (STB.contrast == 'QF - QF0'))).any())
add('results', '29 of 36 same verdict under every method; article rule and Bonferroni agree in all 36', f'{int(STB.all_agree.sum())}; {(STB.article_rule == STB.bonferroni).sum()}',
    '29 and 36', STB.all_agree.sum() == 29 and (STB.article_rule == STB.bonferroni).all())
det = STB[STB.scenario == 'det']
add('results', 'sign-flip agrees with the article rule in every deterministic contrast', f'{(det.signflip == det.article_rule).sum()} of {len(det)}', 'all 12',
    (det.signflip == det.article_rule).all() and len(det) == 12)
neg = STB[(STB[['protocol_rule', 'article_rule', 'bonferroni', 'random_effects']] == 'lower').any(axis=1)]
add('results', 'benefit criterion met under none of five methods', len(neg), 'no circuit-vs-classical contrast lower under any method',
    not neg.contrast.isin(['Q - TR', 'Q - D', 'QF - TR', 'QF - D']).any())
NE = pd.read_csv('results_review5_noE.csv')
s3 = NE[NE.scenario == 's0.3']; s1 = NE[(NE.scenario == 's0.1') & (NE.article_rule != 'inconclusive')]
add('results', 'without E and on E alone: all 24 inconclusive at s0.3; every decided contrast at s0.1 higher error of the circuit',
    f'{(s3.article_rule == "inconclusive").sum()} of {len(s3)}; decided at 0.1: {list(s1.article_rule.unique())}', '24 of 24; only higher',
    len(s3) == 24 and (s3.article_rule == 'inconclusive').all() and (s1.article_rule == 'higher').all())
import json
MO = json.load(open('results_review5_moments.json'))
m3, m1 = MO['sigma=0.3'], MO['sigma=0.1']
add('Section 2', 'E(100): CV 2.8 and median/mean 0.46 at s0.3; 0.45 and 0.91 at s0.1; rate 0.0388',
    f"{m3['cv_E100']:.3f}, {m3['median_over_mean_E100']:.3f}; {m1['cv_E100']:.3f}, {m1['median_over_mean_E100']:.3f}; {m3['sigma2_minus_2mu3']:.4f}",
    'round to stated values', round(m3['cv_E100'], 1) == 2.8 and round(m3['median_over_mean_E100'], 2) == .46 and round(m1['cv_E100'], 2) == .45
    and round(m1['median_over_mean_E100'], 2) == .91 and round(m3['sigma2_minus_2mu3'], 4) == .0388)
import pauli_path_bound as PB
BQ = {o: [PB.bound(o, q, True) for q in range(5)] for o in 'XYZ'}
B0 = [PB.bound('Z', q, False) for q in range(5)]
add('Section 3', 'Pauli-path bounds Q: X 12,10,11,11,12; Y 15,13,14,15,15; Z 14,12,13,14,15; Q0 3', f'{BQ}; {B0}', 'equal',
    BQ == {'X': [12, 10, 11, 11, 12], 'Y': [15, 13, 14, 15, 15], 'Z': [14, 12, 13, 14, 15]} and B0 == [3] * 5)

QC = pd.read_csv('results_scaling_contrasts.csv'); QSC = json.load(open('results_scaling_scales.json'))
q = lambda sp, c: QC[(QC.split == sp) & (QC.contrast == c)].iloc[0]
add('abstract, results, discussion, conclusion', 'QS higher than D on INT 0.040 and EXT 0.375; higher than TR on INT 0.025; QS-Q inconclusive in both splits',
    f"{q('INT','QS - D')['diff']:.4f}, {q('EXT','QS - D')['diff']:.4f}, {q('INT','QS - TR')['diff']:.4f}; QS-Q {q('INT','QS - Q').article_rule}/{q('EXT','QS - Q').article_rule}",
    'differences under the article rule, rounding to stated values',
    q('INT','QS - D').article_rule == 'higher' and q('EXT','QS - D').article_rule == 'higher' and q('INT','QS - TR').article_rule == 'higher'
    and round(q('INT','QS - D')['diff'], 3) == .040 and round(q('EXT','QS - D')['diff'], 3) == .375 and round(q('INT','QS - TR')['diff'], 3) == .025
    and q('INT','QS - Q').article_rule == 'inconclusive' and q('EXT','QS - Q').article_rule == 'inconclusive'
    and (QC.article_rule != 'lower').all() and (QC.protocol_rule != 'lower').all())
add('results, discussion', 'learned scales: 90% between 0.68 and 1.25, max 1.62', f"{QSC['p5']:.3f} to {QSC['p95']:.3f}, max {QSC['max']:.3f}", 'round to stated values',
    round(QSC['p5'], 2) == .68 and round(QSC['p95'], 2) == 1.25 and round(QSC['max'], 2) == 1.62)

T = pd.DataFrame(rows); T.to_csv('claim_table.csv', index=False); print(T.to_string(index=False)); print('ALL HOLD' if T.holds.all() else 'FAILURES')
