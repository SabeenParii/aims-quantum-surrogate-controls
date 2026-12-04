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

# Sixth round: protocol rule primary, inverted Holm test, positive control, exact moments, TRF, LR
R6 = pd.read_csv('results_review6_inference.csv')
m36 = R6[R6.paths == 5]
cnt = lambda col: {k: int((m36[col] == k).sum()) for k in ('higher', 'lower', 'inconclusive')}
add('results (stability table)', 'protocol rule 17/1/18; Holm-inverted 16/0/20; conjunctive 16/0/20', f"{cnt('protocol_rule')}; {cnt('holm_inverted')}; {cnt('conjunctive')}",
    'counts over 36 contrasts', cnt('protocol_rule') == {'higher': 17, 'lower': 1, 'inconclusive': 18} and cnt('holm_inverted') == {'higher': 16, 'lower': 0, 'inconclusive': 20}
    and cnt('conjunctive') == cnt('holm_inverted'))
add('methods', 'Holm-inverted and conjunctive agree in all 36+24', int((R6.holm_inverted == R6.conjunctive).sum()), f'all {len(R6)}', (R6.holm_inverted == R6.conjunctive).all() and len(R6) == 60)
dis = R6[(R6.paths == 5) & (R6.protocol_rule != R6.holm_inverted)]
add('methods, results, abstract', 'protocol rule differs in two of 36: det EXT Q-Q0 and s0.3 EXT QF-QF0', '; '.join(f'{r.scenario} {r.split} {r.contrast}' for r in dis.itertuples()),
    'exactly these two', set(zip(dis.scenario, dis.split, dis.contrast)) == {('det', 'EXT', 'Q - Q0'), ('s0.3', 'EXT', 'QF - QF0')})
r = R6[(R6.paths == 5) & (R6.scenario == 's0.3') & (R6.split == 'EXT') & (R6.contrast == 'QF - QF0')].iloc[0]
r20 = R6[(R6.paths == 20) & (R6.scenario == 's0.3') & (R6.split == 'EXT') & (R6.contrast == 'QF - QF0')].iloc[0]
add('abstract, results, discussion, conclusion', 'entanglement lowered QF error only under protocol rule at s0.3 EXT (-0.034); inconclusive after Holm and with 20 paths',
    f'{r["diff"]:.4f} {r.protocol_rule}/{r.holm_inverted}; 20 paths {r20.protocol_rule}', 'protocol lower, Holm inconclusive, 20 paths inconclusive',
    round(r['diff'], 3) == -.034 and r.protocol_rule == 'lower' and r.holm_inverted == 'inconclusive' and r20.protocol_rule == 'inconclusive')
p20 = R6[R6.paths == 20]
add('results', '20 paths: 8 of 24 higher under protocol rule; 2 of them inconclusive after Holm; none lower', f"{(p20.protocol_rule == 'higher').sum()}, {((p20.protocol_rule == 'higher') & (p20.holm_inverted == 'inconclusive')).sum()}, {(p20.protocol_rule == 'lower').sum()}",
    '8, 2, 0', (p20.protocol_rule == 'higher').sum() == 8 and ((p20.protocol_rule == 'higher') & (p20.holm_inverted == 'inconclusive')).sum() == 2 and (p20.protocol_rule == 'lower').sum() == 0)
add('results, discussion', 'no circuit-vs-classical contrast lower under any rule (36 + 24)', int(((R6[['protocol_rule', 'holm_inverted', 'conjunctive']] == 'lower').any(axis=1) & R6.contrast.isin(['Q - TR', 'Q - D', 'QF - TR', 'QF - D'])).sum()), 'zero',
    not ((R6[['protocol_rule', 'holm_inverted', 'conjunctive']] == 'lower').any(axis=1) & R6.contrast.isin(['Q - TR', 'Q - D', 'QF - TR', 'QF - D'])).any())
OC = pd.read_csv('results_osc_contrasts.csv'); OL = pd.read_csv('results_osc_levels.csv')
o = lambda sp, c: OC[(OC.split == sp) & (OC.contrast == c)].iloc[0]
add('abstract, results, discussion', 'positive control: Q lower than D on INT by 0.433, lower than Q0 on EXT by 0.215, lower than TR INT 0.046 EXT 0.223',
    f"{o('INT','Q - D')['diff']:.4f}, {o('EXT','Q - Q0')['diff']:.4f}, {o('INT','Q - TR')['diff']:.4f}, {o('EXT','Q - TR')['diff']:.4f}", 'lower under all three rules, rounding to stated values',
    all(o(sp, c)[k] == 'lower' for sp, c in (('INT','Q - D'), ('EXT','Q - Q0'), ('INT','Q - TR'), ('EXT','Q - TR')) for k in ('protocol_rule', 'holm_inverted', 'conjunctive'))
    and round(o('INT','Q - D')['diff'], 3) == -.433 and round(o('EXT','Q - Q0')['diff'], 3) == -.215 and round(o('INT','Q - TR')['diff'], 3) == -.046 and round(o('EXT','Q - TR')['diff'], 3) == -.223)
r = o('EXT', 'Q - D')
add('abstract, results, discussion', 'positive control: primary prediction Q < D on EXT not confirmed, -0.060 (-0.124 to 0.005)', f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f}) {r.protocol_rule}",
    'inconclusive', r.protocol_rule == 'inconclusive' and round(r['diff'], 3) == -.060 and round(r.ci_lo, 3) == -.124 and round(r.ci_hi, 3) == .005)
lv = OL.set_index(['kind', 'model']).test_nrmse
add('results', 'positive control EXT mean errors Q 0.376, D 0.436', f"{lv[('EXT','Q')]:.4f}, {lv[('EXT','D')]:.4f}", 'round', round(lv[('EXT','Q')], 3) == .376 and round(lv[('EXT','D')], 3) == .436)
M6 = json.load(open('results_review6_moments.json'))
add('Section 2', 'exact moments: CV of E(100) 4.70 at s0.3 and 0.46 at s0.1; late rate 0.0388', f"{M6['sigma=0.3']['cv_E100']:.3f}, {M6['sigma=0.1']['cv_E100']:.3f}, {M6['sigma=0.3']['rate_EE_late']:.4f}",
    'round to stated values', round(M6['sigma=0.3']['cv_E100'], 2) == 4.70 and round(M6['sigma=0.1']['cv_E100'], 2) == .46 and round(M6['sigma=0.3']['rate_EE_late'], 4) == .0388)
P2 = pd.read_csv('results_review2_runs_contrasts.csv')
t = lambda sp: P2[(P2.family == 'TRF') & (P2.scenario == 'det') & (P2.split == sp) & (P2.contrast == 'TRF - TR')].iloc[0]
add('discussion', 'TRF-TR det: EXT -0.169, INT 0.028, both differences after Holm', f"{t('EXT')['diff']:.4f} {t('EXT').verdict}; {t('INT')['diff']:.4f} {t('INT').verdict}", 'differences, rounding',
    t('EXT').verdict == 'difference' and t('INT').verdict == 'difference' and round(t('EXT')['diff'], 3) == -.169 and round(t('INT')['diff'], 3) == .028)
r = P2[(P2.family == 'LR selected') & (P2.split == 'INT') & (P2.contrast == 'Q - D')].iloc[0]
add('results', 'LR chosen: Q-D det INT 0.041 higher', f"{r['diff']:.4f} {r.verdict}", 'difference', r.verdict == 'difference' and round(r['diff'], 3) == .041)

LC = pd.read_csv('results_long_contrasts.csv'); LL = pd.read_csv('results_long_levels.csv').set_index(['kind', 'model'])
lc = lambda sp, c: LC[(LC.split == sp) & (LC.contrast == c)].iloc[0]
r = lc('EXT', 'Q - D')
add('abstract, results, discussion, conclusion', 'longer training did not close the gap: Q-D EXT 0.315 (0.236 to 0.396) higher; INT Q-D 0.037, Q-TR 0.022 higher; Q-TR EXT inconclusive; QF higher than D and TR in both splits',
    f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f}); {lc('INT','Q - D')['diff']:.4f}, {lc('INT','Q - TR')['diff']:.4f}; {lc('EXT','Q - TR').protocol_rule}",
    'verdicts under all three rules and rounding', round(r['diff'], 3) == .315 and round(r.ci_lo, 3) == .236 and round(r.ci_hi, 3) == .396
    and all(lc(sp, c)[k] == 'higher' for sp, c in (('EXT','Q - D'), ('INT','Q - D'), ('INT','Q - TR'), ('INT','QF - D'), ('INT','QF - TR'), ('EXT','QF - D'), ('EXT','QF - TR')) for k in ('protocol_rule', 'holm_inverted', 'conjunctive'))
    and round(lc('INT','Q - D')['diff'], 3) == .037 and round(lc('INT','Q - TR')['diff'], 3) == .022 and lc('EXT','Q - TR').protocol_rule == 'inconclusive' and not (LC.protocol_rule == 'lower').any())
q, d = LL.loc[('EXT', 'Q')], LL.loc[('EXT', 'D')]
add('results, discussion, limitations', 'longer cap: Q EXT 0.380 to 0.344, D 0.037 to 0.029; Q train R2 0.977 and 0.978; half of Q and D EXT runs at cap',
    f"{q.test5000:.4f}->{q.test_nrmse:.4f}; {d.test5000:.4f}->{d.test_nrmse:.4f}; R2 {q.train_r2_5000:.4f}/{q.train_r2:.4f}; at cap {q.at_cap}, {d.at_cap}", 'round to stated values',
    round(q.test5000, 3) == .380 and round(q.test_nrmse, 3) == .344 and round(d.test5000, 3) == .037 and round(d.test_nrmse, 3) == .029
    and round(q.train_r2, 3) == .978 and round(q.train_r2_5000, 3) == .977 and q.at_cap == .5 and d.at_cap == .5)

# Seventh round: Holm primary, readouts, TRW, exact attainment, amplification, relative margin
import numpy as np
hp = R6[R6.paths == 5]
_ben = int(sum(
    (hp[(hp.scenario == sc) & (hp.split == sp) & hp.contrast.isin([f'{c} - TR', f'{c} - D'])].holm_inverted == 'lower').sum() == 2
    for sc in ('det', 's0.1', 's0.3') for sp in ('INT', 'EXT') for c in ('Q', 'QF')))
add('abstract, methods, results, conclusion', 'benefit criterion (Q-TR and Q-D, QF-TR and QF-D both lower after Holm) met in no setting', _ben, 'zero', _ben == 0)
add('results', 'Holm-adjusted counts over 36: 16 higher, 0 lower, 20 inconclusive; unadjusted differs in two', f"{(hp.holm_inverted == 'higher').sum()}/{(hp.holm_inverted == 'lower').sum()}/{(hp.holm_inverted == 'inconclusive').sum()}; {(hp.holm_inverted != hp.protocol_rule).sum()}",
    '16/0/20; 2', (hp.holm_inverted == 'higher').sum() == 16 and (hp.holm_inverted == 'lower').sum() == 0 and (hp.holm_inverted != hp.protocol_rule).sum() == 2)
p20 = R6[R6.paths == 20]
add('results', '20 paths: 6 higher after Holm, 2 more by interval alone', f"{(p20.holm_inverted == 'higher').sum()}, {((p20.protocol_rule == 'higher') & (p20.holm_inverted != 'higher')).sum()}", '6, 2',
    (p20.holm_inverted == 'higher').sum() == 6 and ((p20.protocol_rule == 'higher') & (p20.holm_inverted != 'higher')).sum() == 2)
r = hp[(hp.scenario == 'det') & (hp.split == 'EXT') & (hp.contrast == 'Q - Q0')].iloc[0]
add('results', 'det EXT Q-Q0 0.180, Holm p 0.081, interval 0.008 to 0.327', f"{r['diff']:.4f}, {r.p_inv_holm:.4f}, {r.ci_lo:.4f} to {r.ci_hi:.4f}", 'round',
    round(r['diff'], 3) == .180 and round(r.p_inv_holm, 3) == .081 and round(r.ci_lo, 3) == .008 and round(r.ci_hi, 3) == .327 and r.holm_inverted == 'inconclusive')
RO = pd.read_csv('results_r7_readout.csv').set_index(['features', 'model', 'split'])
g = lambda f, m, sp, c='test': RO.loc[(f, m, sp), c]
rq, rd, rq0, rtr = (g('random, as initialized', m, 'EXT') for m in ('Q', 'D', 'Q0', 'TR'))
add('abstract, discussion', 'random Q readout EXT mean 0.50 (median 0.33), tanh 0.007, Q0 and TR 0.12; rule: function class', f"{rq:.4f} ({g('random, as initialized','Q','EXT','test_median'):.4f}), {rd:.4f}, {rq0:.4f}, {rtr:.4f}",
    'Q >= 0.3 and D < 0.05; rounding', rq >= .3 and rd < .05 and round(rq, 2) == .50 and round(g('random, as initialized','Q','EXT','test_median'), 2) == .33 and round(rd, 3) == .007 and round(rq0, 2) == .12 and round(rtr, 2) == .12)
add('discussion', 'every readout train error <= 0.004; trained Q readout EXT 0.49 vs network 0.38; INT readouts <= 0.007 vs networks 0.008 to 0.043',
    f"{RO.train.max():.4f}; {g('trained (main runs)','Q','EXT'):.4f} vs {g('trained (main runs)','Q','EXT','network_test'):.4f}; {RO.xs('INT', level='split').test.max():.4f}",
    'round', RO.train.max() <= .0045 and round(g('trained (main runs)','Q','EXT'), 2) == .49 and round(g('trained (main runs)','Q','EXT','network_test'), 2) == .38
    and RO.xs('INT', level='split').test.max() < .0075 and round(RO.xs('INT', level='split').network_test.min(), 3) == .008 and round(RO.xs('INT', level='split').network_test.max(), 3) == .043)
TW = pd.read_csv('results_r7_trw.csv')
t = lambda sp, c: TW[(TW.split == sp) & (TW.contrast == c)].iloc[0]
add('abstract, results, discussion, conclusion', 'TRW: Q-TRW EXT 0.127 (0.067 to 0.183) higher after Holm; INT inconclusive', f"{t('EXT','Q - TRW')['diff']:.4f} ({t('EXT','Q - TRW').ci_lo:.4f}, {t('EXT','Q - TRW').ci_hi:.4f}) {t('EXT','Q - TRW').holm_verdict}; INT {t('INT','Q - TRW').holm_verdict}",
    'round', round(t('EXT','Q - TRW')['diff'], 3) == .127 and round(t('EXT','Q - TRW').ci_lo, 3) == .067 and round(t('EXT','Q - TRW').ci_hi, 3) == .183 and t('EXT','Q - TRW').holm_verdict == 'higher' and t('INT','Q - TRW').holm_verdict == 'inconclusive')
_O = pd.concat([A.load('runs_trw')]) if False else None
import analysis as A
OO = A.load('runs_trw')
add('results', 'TRW mean EXT error 0.249', f"{OO[OO.kind == 'EXT'].test_macro_nrmse.mean():.4f}", 'round', round(OO[OO.kind == 'EXT'].test_macro_nrmse.mean(), 3) == .249)
EXJ = json.load(open('results_r7_exact.json'))
ok = all(r['nonzero'] and r['highest_power_half'] == r['bound'] for n in ('Q', 'Q0') for r in EXJ[n])
add('Section 3', 'exact attainment: every leading coefficient nonzero, degree equals bound; smallest |c| for Q 3.9e-8', f"{ok}; {min(r['coef_abs'] for r in EXJ['Q']):.2e}", 'True; 3.9e-08',
    ok and f"{min(r['coef_abs'] for r in EXJ['Q']):.1e}" == '3.9e-08')
c = np.cos(0.7 * np.pi); kap = lambda s: (1 + c - 2 * np.cos(np.pi * s)) / (1 - c); Td = lambda d, x: np.cosh(d * np.arccosh(x))
add('Section 6.1', 'kappa 1.28 at 0.8, 1.52 at 1; T15 1.2e6, T3 9.5; line 1.9', f"{kap(0.8):.4f}, {kap(1):.4f}, {Td(15, kap(1)):.3g}, {Td(3, kap(1)):.3g}, {(2 - 0.7) / 0.7:.3f}",
    'round', round(kap(0.8), 2) == 1.28 and round(kap(1), 2) == 1.52 and round(Td(15, kap(1)) / 1e6, 1) == 1.2 and round(Td(3, kap(1)), 1) == 9.5 and round((2 - .7) / .7, 1) == 1.9)
RM = pd.read_csv('results_r7_relmargin.csv')
e5, e20 = RM[(RM.paths == 5)], RM[(RM.paths == 20)]
add('limitations', 'relative margin: 0 of 36 five-path, 4 of 24 twenty-path, all s0.3 EXT', f"{e5.equivalent_rel.sum()} of {len(e5)}; {e20.equivalent_rel.sum()} of {len(e20)}; {set(zip(e20[e20.equivalent_rel].scenario, e20[e20.equivalent_rel].split))}",
    'as stated', e5.equivalent_rel.sum() == 0 and len(e5) == 36 and e20.equivalent_rel.sum() == 4 and len(e20) == 24 and set(zip(e20[e20.equivalent_rel].scenario, e20[e20.equivalent_rel].split)) == {('s0.3', 'EXT')})

CU = pd.read_csv('results_r7_curves.csv').set_index(['split', 'model'])
qi, oth = CU.loc[('INT', 'Q'), 'final_loss'], CU.loc['INT'].drop('Q').final_loss
add('discussion', 'curves: EXT final loss Q 1.8e-5, D 1.5e-5; all improving at cap; INT Q best epoch 1298 vs D 2617; Q INT loss about six times others',
    f"{CU.loc[('EXT','Q'),'final_loss']:.2e}, {CU.loc[('EXT','D'),'final_loss']:.2e}; {CU.loc['EXT'].epoch_1pct.min()}; {CU.loc[('INT','Q'),'best_epoch']}, {CU.loc[('INT','D'),'best_epoch']}; ratio {qi / oth.max():.1f} to {qi / oth.min():.1f}",
    'round', f"{CU.loc[('EXT','Q'),'final_loss']:.1e}" == '1.8e-05' and f"{CU.loc[('EXT','D'),'final_loss']:.1e}" == '1.5e-05' and CU.loc['EXT'].epoch_1pct.min() >= 4900
    and CU.loc[('INT','Q'),'best_epoch'] == 1298 and CU.loc[('INT','D'),'best_epoch'] == 2617 and 5 <= qi / oth.max() and qi / oth.min() <= 7.5)

AB = json.load(open('results_r8_abscissa.json'))['sigma=0.3']
add('Section 2', 'Corollary 2.2: block abscissae -0.038 and -0.090 below 0.0388', f"{AB['abscissa_XBCR']:.4f}, {AB['abscissa_cross']:.4f}, {AB['E_block']:.4f}, full {AB['abscissa_full']:.4f}", 'round; full equals E block',
    round(AB['abscissa_XBCR'], 3) == -.038 and round(AB['abscissa_cross'], 3) == -.090 and abs(AB['abscissa_full'] - AB['E_block']) < 1e-12 and AB['abscissa_XBCR'] < AB['E_block'])
h5 = R6[R6.paths == 5]
g5 = lambda sc, sp, c: h5[(h5.scenario == sc) & (h5.split == sp) & (h5.contrast == c)].iloc[0]
r = g5('s0.3', 'EXT', 'QF - QF0')
add('results', 'QF-QF0 s0.3 EXT -0.034 (-0.076, -0.005), interval lower, Holm p 0.071', f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f}) {r.protocol_rule}, {r.p_inv_holm:.4f}", 'round',
    round(r['diff'], 3) == -.034 and round(r.ci_lo, 3) == -.076 and round(r.ci_hi, 3) == -.005 and r.protocol_rule == 'lower' and round(r.p_inv_holm, 3) == .071)
p20 = R6[R6.paths == 20]
add('results', '20 paths: 8 of 24 interval above zero, 6 also after Holm, none below', f"{(p20.protocol_rule == 'higher').sum()}, {(p20.holm_inverted == 'higher').sum()}, {(p20.protocol_rule == 'lower').sum()}", '8, 6, 0',
    (p20.protocol_rule == 'higher').sum() == 8 and (p20.holm_inverted == 'higher').sum() == 6 and (p20.protocol_rule == 'lower').sum() == 0)
add('results', 'det: Q higher than TR and Q0 on INT; QF higher than TR and QF0 in both splits (interval)', str([g5('det', sp, c).protocol_rule for sp, c in (('INT','Q - TR'),('INT','Q - Q0'),('INT','QF - TR'),('EXT','QF - TR'),('INT','QF - QF0'),('EXT','QF - QF0'))]),
    'all higher', all(g5('det', sp, c).protocol_rule == 'higher' for sp, c in (('INT','Q - TR'),('INT','Q - Q0'),('INT','QF - TR'),('EXT','QF - TR'),('INT','QF - QF0'),('EXT','QF - QF0'))))
add('results', 's0.1: QF higher than all on INT and than D on EXT; s0.3: all Q inconclusive, QF-TR INT higher',
    str([g5('s0.1','INT',c).protocol_rule for c in ('QF - TR','QF - D','QF - QF0')] + [g5('s0.1','EXT','QF - D').protocol_rule] + [g5('s0.3',sp,c).protocol_rule for sp in ('INT','EXT') for c in ('Q - TR','Q - D','Q - Q0')] + [g5('s0.3','INT','QF - TR').protocol_rule]),
    'as stated', all(g5('s0.1','INT',c).protocol_rule == 'higher' for c in ('QF - TR','QF - D','QF - QF0')) and g5('s0.1','EXT','QF - D').protocol_rule == 'higher'
    and all(g5('s0.3',sp,c).protocol_rule == 'inconclusive' for sp in ('INT','EXT') for c in ('Q - TR','Q - D','Q - Q0')) and g5('s0.3','INT','QF - TR').protocol_rule == 'higher')

# ---- r9 checks (posthoc_r9_plan.txt)
AM = pd.read_csv('results_r9_amplify.csv').set_index(['features', 'model'])
a = lambda f, m, c='A1_median_1e-09': AM.loc[(f, m), c]
add('Section 3.4', 'A(1) medians at tol 1e-9: Q trained 3.9e4 (random 7.2e4, rank 16); Q0 314 (rank 7); line 1.86; D trained 6.6e2 to 1.2e5 and TR trained 5.0e3 to 1.0e6 over tolerances',
    f"{a('trained','Q'):.3g} ({a('random','Q'):.3g}, {a('trained','Q','rank_median_1e-09'):g}); {a('trained','Q0'):.4g} ({a('trained','Q0','rank_median_1e-09'):g}); {a('reference','line in s'):.3g}; D {a('trained','D','A1_median_1e-06'):.3g}-{a('trained','D','A1_median_1e-12'):.3g}; TR {a('trained','TR','A1_median_1e-06'):.3g}-{a('trained','TR','A1_median_1e-12'):.3g}",
    'round', f"{a('trained','Q'):.1e}" == '3.9e+04' and f"{a('random','Q'):.1e}" == '7.2e+04' and a('trained','Q','rank_median_1e-09') == 16 and round(a('trained','Q0')) == 314
    and a('trained','Q0','rank_median_1e-09') == 7 and round(a('reference','line in s'), 2) == 1.86 and f"{a('trained','D','A1_median_1e-06'):.1e}" == '6.6e+02' and f"{a('trained','D','A1_median_1e-12'):.1e}" == '1.2e+05'
    and f"{a('trained','TR','A1_median_1e-06'):.1e}" == '5.0e+03' and f"{a('trained','TR','A1_median_1e-12'):.1e}" == '1.0e+06')
TF = pd.read_csv('results_r9_trainfit.csv').set_index(['kind', 'model'])
add('discussion', 'training R2: EXT Q median 0.9997, D 0.9998, Q mean 0.977 with 1 of 10 below 0.99; INT Q 4 of 10 below 0.99',
    f"{TF.loc[('EXT','Q'),'train_r2_median']:.4f}, {TF.loc[('EXT','D'),'train_r2_median']:.4f}, {TF.loc[('EXT','Q'),'train_r2_mean']:.4f}, {TF.loc[('EXT','Q'),'runs_r2_below_099']}, {TF.loc[('INT','Q'),'runs_r2_below_099']}",
    'round', round(TF.loc[('EXT','Q'),'train_r2_median'], 4) == .9997 and round(TF.loc[('EXT','D'),'train_r2_median'], 4) == .9998 and round(TF.loc[('EXT','Q'),'train_r2_mean'], 3) == .977
    and TF.loc[('EXT','Q'),'runs_r2_below_099'] == 1 and TF.loc[('INT','Q'),'runs_r2_below_099'] == 4)
OR = pd.read_csv('results_r9_osc_readout.csv'); OR['m'] = np.where(OR.features == 'oracle', 'oracle', OR.model); OR = OR.set_index(['features', 'm', 'split'])
o = lambda f, m, sp, c='test': OR.loc[(f, m, sp), c]
add('results, discussion', 'forced model readouts EXT: oracle 0, random TRW 0.06, random Q 0.37, random Q0 1.87, TR 1.84, D 1.62; trained D 1.74 with network training R2 -0.33 EXT and 0.67 INT',
    f"{o('oracle','oracle','EXT'):.1e}, {o('random','TRW','EXT'):.3f}, {o('random','Q','EXT'):.3f}, {o('random','Q0','EXT'):.3f}, {o('random','TR','EXT'):.3f}, {o('random','D','EXT'):.3f}, {o('trained','D','EXT'):.3f}, {o('trained','D','EXT','network_train_r2'):.3f}, {o('trained','D','INT','network_train_r2'):.3f}",
    'round', o('oracle','oracle','EXT') < 1e-8 and round(o('random','TRW','EXT'), 2) == .06 and round(o('random','Q','EXT'), 2) == .37 and round(o('random','Q0','EXT'), 2) == 1.87
    and round(o('random','TR','EXT'), 2) == 1.84 and round(o('random','D','EXT'), 2) == 1.62 and round(o('trained','D','EXT'), 2) == 1.74
    and round(o('trained','D','EXT','network_train_r2'), 2) == -.33 and round(o('trained','D','INT','network_train_r2'), 2) == .67)

TS = pd.read_csv('results_r9_trainsel.csv'); TSL = pd.read_csv('results_r9_trainsel_levels.csv').set_index(['kind', 'model'])
ts = lambda sp, c: TS[(TS.split == sp) & (TS.contrast == c)].iloc[0]
cs = [(c, round(ts('EXT', c)['diff'], 3), round(ts('EXT', c).ci_lo, 3), round(ts('EXT', c).ci_hi, 3), ts('EXT', c).interval_verdict, ts('EXT', c).holm_verdict) for c in ('Q - D', 'Q - Q0', 'Q - TR', 'Q - TRW')]
add('abstract, results, discussion, conclusion', 'training-loss selection EXT: Q-D -0.263 (-0.339,-0.187), Q-Q0 -0.239, Q-TR -0.251 lower; Q-TRW 0.149 (0.077,0.215) higher; all also after Holm', str(cs), 'round; interval and Holm agree',
    cs[0][1:4] == (-.263, -.339, -.187) and cs[1][1] == -.239 and cs[2][1] == -.251 and cs[3][1:4] == (.149, .077, .215)
    and all(x[4] == x[5] == 'lower' for x in cs[:3]) and cs[3][4] == cs[3][5] == 'higher')
add('results', 'training-loss selection: training R2 >= 0.998; EXT means TRW 0.24, Q 0.39, Q0/TR/D 0.63 to 0.65', f"{TSL.train_r2.min():.4f}; {TSL.loc[('EXT','TRW'),'test']:.3f}, {TSL.loc[('EXT','Q'),'test']:.3f}, {TSL.loc[[('EXT','Q0'),('EXT','TR'),('EXT','D')],'test'].round(3).tolist()}", 'round',
    TSL.train_r2.min() >= .998 and round(TSL.loc[('EXT','TRW'),'test'], 2) == .24 and round(TSL.loc[('EXT','Q'),'test'], 2) == .39
    and round(TSL.loc[[('EXT','Q0'),('EXT','TR'),('EXT','D')],'test'].min(), 2) == .63 and round(TSL.loc[[('EXT','Q0'),('EXT','TR'),('EXT','D')],'test'].max(), 2) == .65)

# ---- r10 checks (posthoc_r10_plan.txt)
DS = pd.read_csv('results_r10_detsel.csv'); DL = pd.read_csv('results_r10_detsel_levels.csv').set_index(['kind', 'model'])
d = lambda sp, c: DS[(DS.split == sp) & (DS.contrast == c)].iloc[0]
add('results, conclusions', 'det training-loss selection: Q-D EXT 0.365 (0.269, 0.457); Q-Q0 EXT 0.202 (0.037, 0.352) both Holm; means Q 0.402, D 0.036; INT Q-D 0.008, Q-Q0 0.007 higher; all at cap; train R2 >= 0.9997',
    f"{d('EXT','Q - D')['diff']:.4f} {d('EXT','Q - Q0')['diff']:.4f} {DL.train_r2.min():.5f}", 'round',
    (round(d('EXT','Q - D')['diff'], 3), round(d('EXT','Q - D').ci_lo, 3), round(d('EXT','Q - D').ci_hi, 3)) == (.365, .269, .457)
    and (round(d('EXT','Q - Q0')['diff'], 3), round(d('EXT','Q - Q0').ci_lo, 3), round(d('EXT','Q - Q0').ci_hi, 3)) == (.202, .037, .352)
    and d('EXT','Q - D').holm_verdict == d('EXT','Q - Q0').holm_verdict == 'higher' and round(DL.loc[('EXT','Q'),'test'], 3) == .402 and round(DL.loc[('EXT','D'),'test'], 3) == .036
    and round(d('INT','Q - D')['diff'], 3) == .008 and round(d('INT','Q - Q0')['diff'], 3) == .007 and d('INT','Q - D').interval_verdict == d('INT','Q - Q0').interval_verdict == 'higher'
    and (DL.at_cap == 10).all() and DL.train_r2.min() >= .9997)
RG = pd.read_csv('results_r10_readout_gcv.csv')
g = lambda f, m, sp, c: RG[(RG.features.str.startswith(f)) & (RG.model == m) & (RG.split == sp) & (RG.criterion == c)].iloc[0].test
add('discussion', 'GCV readouts EXT: random Q 3.9, TR 1.2, Q0 0.45, tanh 0.079; trained Q 2.1, D 0.055', f"{g('random','Q','EXT','GCV'):.3f} {g('random','TR','EXT','GCV'):.3f} {g('random','Q0','EXT','GCV'):.3f} {g('random','D','EXT','GCV'):.4f} {g('trained','Q','EXT','GCV'):.3f} {g('trained','D','EXT','GCV'):.4f}", 'round',
    round(g('random','Q','EXT','GCV'), 1) == 3.9 and round(g('random','TR','EXT','GCV'), 1) == 1.2 and round(g('random','Q0','EXT','GCV'), 2) == .45 and round(g('random','D','EXT','GCV'), 3) == .079
    and round(g('trained','Q','EXT','GCV'), 1) == 2.1 and round(g('trained','D','EXT','GCV'), 3) == .055)
FG = pd.read_csv('results_r10_fit_gcv.csv'); fg = lambda b: FG[(FG.basis.str.startswith(b)) & (FG.criterion == 'GCV')].iloc[0].extrap
add('table ridge', 'GCV fixed-basis extrapolation: 0.438, 0.449, 4.906, 9.604, 1.568, 0.383, 0.074', ' '.join(f'{fg(b):.3f}' for b in ('trigonometric, degree 1', 'trigonometric, degree 3', 'trigonometric, degree 5', 'trigonometric, degree 10', 'trigonometric, degree 15', 'linear', '15 tanh')), 'round',
    [round(fg(b), 3) for b in ('trigonometric, degree 1', 'trigonometric, degree 3', 'trigonometric, degree 5', 'trigonometric, degree 10', 'trigonometric, degree 15', 'linear', '15 tanh')] == [.438, .449, 4.906, 9.604, 1.568, .383, .074])
SH = pd.read_csv('results_r10_sharp.csv')
add('section 3.4', 'LP equals T_2d(rho(1)) to six significant digits for d = 1, 2, 3, 5', str(SH.ratio.round(7).tolist()), 'relative difference < 5e-6', bool((abs(SH.ratio - 1) < 5e-6).all()))
import re as _re
_lv = pd.concat([pd.read_csv('results/levels.csv'), pd.read_csv('results_amend1/levels.csv')])
import os as _os
_HAVE_MS = _os.path.exists('manuscript/aims/aims_main.tex')
if not _HAVE_MS: print('Manuscript source not found: the checks that read its tables are skipped.')
if _HAVE_MS:
    _s = open('manuscript/aims/aims_main.tex').read(); _i = _s.index(r'\label{tab:levels}'); _blk = _s[_i:_s.index(r'\end{tabular}', _i)]
    _ok = True; _ds = None
    for _l in [l for l in _blk.split('\n') if '&' in l and 'Setting' not in l and 'without' not in l]:
        _c = [x.strip() for x in _l.replace('\\\\', '').split('&')]
        if _c[0]: _ds = {'Deterministic': 'det', '$\\sigma=0.1$': 's0.1', '$\\sigma=0.3$': 's0.3'}[_c[0]]
        for _m, _cell in zip(['Q', 'Q0', 'TR', 'D', 'QF', 'QF0'], _c[2:]):
            _mu, _sd = _re.findall(r'[\d.]+', _cell); _r = _lv[(_lv.dataset == _ds) & (_lv.kind == _c[1]) & (_lv.model == _m)].iloc[0]
            _ok &= f"{_r.test_nrmse:.3f}" == _mu and f"{_r.test_nrmse_sd:.3f}" == _sd
    add('table levels', 'every mean and standard deviation of the levels table', '36 cells', 'round', bool(_ok))

# ---- additions of 4 December 2026
import json as _json
_X = pd.read_csv('results_extra_contrasts.csv'); _P2 = pd.read_csv('results_review2_runs_contrasts.csv')
r = _X[(_X.scenario == 'detalt') & (_X.split == 'EXT') & (_X.contrast == 'Q - D')].iloc[0]
add('results 5.1', 'second initial state: Q-D det EXT 0.319 (0.231 to 0.410)', f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f})", 'difference, rounds as stated',
    r.verdict == 'difference' and (round(r['diff'], 3), round(r.ci_lo, 3), round(r.ci_hi, 3)) == (.319, .231, .410))
r = _P2[(_P2.family == 'LIN') & (_P2.split == 'EXT') & (_P2.contrast == 'Q - D')].iloc[0]
add('results 5.1', 'linear output: Q-D det EXT 0.445 (0.338 to 0.549)', f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f})", 'rounds as stated',
    (round(r['diff'], 3), round(r.ci_lo, 3), round(r.ci_hi, 3)) == (.445, .338, .549))
_C = pd.read_csv('results/contrasts.csv'); _A = pd.read_csv('results_amend1/contrasts.csv')
q = _C[(_C.scenario != 'det') & _C.contrast.isin(['Q - TR', 'Q - D'])].ci_lo.min(); qf = _A[(_A.scenario != 'det') & _A.contrast.isin(['QF - TR', 'QF - D'])].ci_lo.min()
add('results 5.1', 'noisy data: intervals exclude a benefit of Q over TR or D larger than 0.067 and of QF larger than 0.044', f'{q:.4f}; {qf:.4f}', 'minimum lower bound rounds to -0.067 and -0.044',
    round(q, 3) == -0.067 and round(qf, 3) == -0.044)
import json as _j
pat = {'val': {'Q': 'runs_osc/osc_0_EXT_Q_{}.json', 'Q0': 'runs_osc/osc_0_EXT_Q0_{}.json', 'D': 'runs_osc/osc_0_EXT_D_{}.json', 'TRW': 'runs_trw/osc_0_EXT_TRW_{}.json'},
       'ts': {m: f'runs_trainsel/osc_0_EXT_{m}_' + '{}.json' for m in ('Q', 'Q0', 'D', 'TRW')}}
ranks = []
for lab, pp in pat.items():
    for m, f in pp.items():
        v = np.array([_j.load(open(f.format(k)))['test_macro_nrmse'] for k in range(10)]); ranks.append(int((v < v[0]).sum()) + 1)
add('figure 3 caption', 'seed 0 ranks between the second and the eighth of ten seeds for every model and selection rule', str(ranks), 'min 2, max 8', min(ranks) == 2 and max(ranks) == 8)
add('conclusions', 'at the strictest tolerance (1e-12) the constant of trained D (1.2e5) exceeded that of trained Q (3.9e4)', f"D {a('trained','D','A1_median_1e-12'):.3g}; Q {a('trained','Q','A1_median_1e-12'):.3g}",
    'D > Q, rounds as stated', a('trained','D','A1_median_1e-12') > a('trained','Q','A1_median_1e-12') and f"{a('trained','D','A1_median_1e-12'):.1e}" == '1.2e+05' and f"{a('trained','Q','A1_median_1e-12'):.1e}" == '3.9e+04')
_L = pd.read_csv('results/contrasts.csv'); _A2 = pd.read_csv('results_amend1/contrasts.csv')
_dd = list(_L[(_L.scenario == 'det') & (_L.contrast == 'Q - D')]['diff']) + list(_A2[(_A2.scenario == 'det') & (_A2.contrast == 'QF - D')]['diff'])
add('conclusions', 'D lower deterministic error than both circuits in both splits, by 0.035 to 0.540', str([round(x, 4) for x in _dd]), 'all positive differences, min rounds to 0.035, max 0.540',
    min(_dd) > 0 and round(min(_dd), 3) == .035 and round(max(_dd), 3) == .540)
r = _A2[(_A2.scenario == 'det') & (_A2.split == 'EXT') & (_A2.contrast == 'QF - D')].iloc[0]
add('abstract', 'QF-D det EXT 0.540 (0.428 to 0.668)', f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f})", 'rounds as stated', (round(r['diff'], 3), round(r.ci_lo, 3), round(r.ci_hi, 3)) == (.540, .428, .668))

# ---- additions of the r13 edit (4 December 2026)
_P20 = pd.read_csv('results_paths20_contrasts.csv')
q20 = _P20[_P20.contrast.isin(['Q - TR', 'Q - D'])].ci_lo.min(); qf20 = _P20[_P20.contrast.isin(['QF - TR', 'QF - D'])].ci_lo.min()
add('results 5.1', 'with 20 paths the excluded benefits fell to 0.038 (Q) and 0.025 (QF)', f'{q20:.4f}; {qf20:.4f}', 'minimum lower bound rounds to -0.038 and -0.025',
    round(q20, 3) == -0.038 and round(qf20, 3) == -0.025)
if _HAVE_MS:
    _M4 = pd.read_csv('results_review4_macro4.csv').set_index(['dataset', 'kind']).loc[('det', 'EXT')]
    _row = [l for l in _blk.split('\n') if 'without' in l][0]
    _vals = [x.strip().rstrip('\\').split(' ')[0] for x in _row.split('&')[2:]]
    add('table levels', 'EXT without E row: 0.334, 0.192, 0.294, 0.009, 0.511, 0.325', ', '.join(_vals), 'round',
        _vals == [f'{_M4[m]:.3f}' for m in ['Q', 'Q0', 'TR', 'D', 'QF', 'QF0']])
    _tc = open('manuscript/tab_contrasts.tex').read(); _SF = pd.read_csv('results_review3_signflip.csv'); _okp = True; _n = 0
    _spl = None; _cmap = {'TR': 'TR', 'D': 'D', 'no CNOT': 'Q0'}
    for _l in _tc.split('\n'):
        if _l.startswith('$\\sigma'): break
        if not _l.startswith(('Deterministic', ' &')) or '&' not in _l or 'multicolumn' in _l: continue
        _c = [x.strip().rstrip('\\') for x in _l.split('&')]
        if _c[0] and _c[0] != 'Deterministic': break
        if _c[1]: _spl = _c[1]
        for _fam, _pre, _p in (('main', 'Q', _c[6]), ('amend', 'QF', _c[10])):
            _ref = f'{_pre} - ' + (_pre + '0' if _cmap[_c[2]] == 'Q0' else _cmap[_c[2]])
            _r = _SF[(_SF.split == _spl) & (_SF.family == _fam) & (_SF.contrast == _ref)].iloc[0]; _n += 1
            _okp &= f'{_r.p_signflip_holm:.3f}' == _p
    add('table contrasts', 'exact sign-flip Holm p for every deterministic contrast', f'{_n} cells', 'round', _okp and _n == 12)
_lin = _P2[(_P2.family == 'LIN') & (_P2.split == 'EXT') & (_P2.contrast == 'Q - D')].iloc[0]['diff']
_tsl = pd.read_csv('results_r10_detsel.csv'); _tsl = _tsl[(_tsl.split == 'EXT') & (_tsl.contrast == 'Q - D')].iloc[0]['diff']
add('abstract', 'gap stayed above 0.3 with a linear output and with selection by the training loss', f'{_lin:.3f}; {_tsl:.3f}', 'both > 0.3', _lin > 0.3 and _tsl > 0.3)
_alt = _X[(_X.scenario == 'detalt') & (_X.split == 'EXT') & (_X.contrast == 'Q - D')].iloc[0]
_three = [_lin, _alt['diff'], _tsl]
_r3 = [_P2[(_P2.family == 'LIN') & (_P2.split == 'EXT') & (_P2.contrast == 'Q - D')].iloc[0], _alt, pd.read_csv('results_r10_detsel.csv').query("split == 'EXT' and contrast == 'Q - D'").iloc[0]]
add('abstract, conclusions', 'post hoc: Q higher error than D with linear output 0.445, second state 0.319, training-loss selection 0.365; every interval above zero', ', '.join(f'{x:.4f}' for x in _three),
    'rounds as stated; all lower bounds > 0', [round(x, 3) for x in _three] == [.445, .319, .365] and all(r.ci_lo > 0 for r in _r3))

# ---- additions of r17 (5 December 2026)
_PT = pd.read_csv('results_r17_pat75.csv'); r = _PT[(_PT.split == 'EXT') & (_PT.contrast == 'Q - D')].iloc[0]
add('table decisive', 'published patience 75: Q-D det EXT 0.339 (0.228 to 0.458)', f"{r['diff']:.4f} ({r.ci_lo:.4f}, {r.ci_hi:.4f})", 'rounds as stated, difference',
    (round(r['diff'], 3), round(r.ci_lo, 3), round(r.ci_hi, 3)) == (.339, .228, .458) and r.ci_lo > 0)
_CN = pd.read_csv('results_r17_cond.csv').set_index(['split', 'model'])
add('discussion 6.1', 'median condition number det EXT: Q 9.8e5, D 1.9e13', f"Q {_CN.loc[('EXT','Q'),'median_cond']:.2g}; D {_CN.loc[('EXT','D'),'median_cond']:.2g}", 'rounds as stated',
    f"{_CN.loc[('EXT','Q'),'median_cond']:.1e}" == '9.8e+05' and f"{_CN.loc[('EXT','D'),'median_cond']:.1e}" == '1.9e+13')
_TR2 = pd.read_csv('results_r17_trainr2.csv')
add('results 5.2', 'deterministic median training R2 at least 0.995 for every model', f"min {_TR2[_TR2.dataset=='det']['median'].min():.4f}", '>= 0.995', _TR2[_TR2.dataset=='det']['median'].min() >= 0.995)
import glob as _g
_neg = {}
for _f in _g.glob('runs/s*.json'):
    _d = _json.load(open(_f)); _neg.setdefault(_d['model'], []).append(_d['train_macro_r2'] < 0)
_cnt = sorted(sum(v) for v in _neg.values())
add('results 5.2', 'noisy data: 17 to 25 of 100 runs per model with negative macro training R2', str(_cnt), 'min 17, max 25, 100 runs each', _cnt[0] == 17 and _cnt[-1] == 25 and all(len(v) == 100 for v in _neg.values()))
# ---- additions of r18 (5 December 2026)
_SP = pd.read_csv('results_r18_spectrum.csv'); _q = _SP[_SP.model == 'Q']; _qf = _SP[_SP.model == 'QF']
add('section 3, discussion 6.1', 'trained Q: above 5pi 6% of feature variance (0.2% to 37%), above 3pi 25%; QF above 5pi 43%; Q0 none',
    f"{_q.share_above_5pi.mean():.4f} ({_q.share_above_5pi.min():.4f}-{_q.share_above_5pi.max():.4f}); {_q.share_above_3pi.mean():.4f}; QF {_qf.share_above_5pi.mean():.4f}",
    'rounds as stated',
    (round(100 * _q.share_above_5pi.mean()), round(100 * _q.share_above_5pi.min(), 1), round(100 * _q.share_above_5pi.max()), round(100 * _q.share_above_3pi.mean()), round(100 * _qf.share_above_5pi.mean()))
    == (6, 0.2, 37, 25, 43) and _SP[_SP.model == 'Q0'].share_above_3pi.max() < 1e-20)
_NC = pd.read_csv('results_r18_noconst.csv'); _qd = _NC[(_NC.split == 'EXT') & (_NC.contrast == 'Q - D')].set_index('scenario')
add('discussion 6.2', 'without runs of negative training R2: Q-D EXT 0.168 (s0.1) and 0.062 (s0.3), both higher; no circuit significantly lower than a classical layer',
    f"{_qd.loc['s0.1','diff']:.4f} {_qd.loc['s0.1','holm_verdict']}; {_qd.loc['s0.3','diff']:.4f} {_qd.loc['s0.3','holm_verdict']}; verdicts {sorted(set(_NC.holm_verdict))}",
    'rounds as stated; no lower verdict',
    round(_qd.loc['s0.1','diff'], 3) == .168 and round(_qd.loc['s0.3','diff'], 3) == .062 and set(_qd.holm_verdict) == {'higher'}
    and 'lower' not in set(_NC.holm_verdict) and 'lower' not in set(_NC.interval_verdict))
_ok60 = all(abs(_j.load(open(f))['rerun'] - _j.load(open(f))['stored']) < 1e-12 for f in _g.glob('runs_curves/r17_*.json')) and len(_g.glob('runs_curves/r17_*.json')) == 60
add('figure curves', 'the 60 re-runs (Q, Q0, QF, QF0, TR, D) reproduced every stored test error', f"{len(_g.glob('runs_curves/r17_*.json'))} files", 'difference < 1e-12', _ok60)
T = pd.DataFrame(rows); T.to_csv('claim_table.csv', index=False); print(T.to_string(index=False)); print('ALL HOLD' if T.holds.all() else 'FAILURES')
