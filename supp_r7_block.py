# ---- tables S19 to S25 (inferential sensitivity, readouts, TRW, training curves, exact attainment, secondary outcomes, relative margin)
import json as _json
STAB = r"""\begin{table}[h]\centering\small
\caption{Verdicts of the 36 prespecified and amendment contrasts under six inferential methods (post hoc comparison). Higher and lower refer to the error of the circuit; the sign-flip test applies to the 12 deterministic contrasts only. Twenty-nine contrasts had the same verdict under every method. The Holm-adjusted inverted test, the earlier conjunctive rule and the simultaneous Bonferroni intervals agreed in all 36, and the exact sign-flip test agreed with them in every deterministic contrast (Table S10). The unadjusted interval differed from them in deterministic extrapolation Q$-$Q0 and QF$-$QF0 at $\sigma=0.3$ on extrapolation. With Holm correction over all 18 prespecified contrasts instead of within each setting, only Q$-$TR on deterministic interpolation would become inconclusive. The random-effects analysis was the most conservative: Q$-$TR on deterministic interpolation, the three contrasts of QF on interpolation at $\sigma=0.1$ and QF$-$TR on interpolation at $\sigma=0.3$ were no longer significant, whereas Q$-$D remained significant on deterministic interpolation and extrapolation and at $\sigma=0.1$ on extrapolation. The Monte Carlo standard error of a bootstrap $p$-value was at most 0.005.}\label{s:stab}
\begin{tabular}{lrrr}\toprule
Method & Higher error & Lower error & Inconclusive\\\midrule
Unadjusted 95\% interval (per-contrast rule of the protocol) & 17 & 1 & 18\\
Holm-adjusted inverted test & 16 & 0 & 20\\
Conjunctive rule: interval and centered Holm $p$ & 16 & 0 & 20\\
Simultaneous Bonferroni interval & 16 & 0 & 20\\
Random-effects $t$ interval, Holm & 11 & 0 & 25\\
Exact sign-flip test, Holm (deterministic) & 10 of 12 & 0 & 2 of 12\\\bottomrule
\end{tabular}\end{table}"""
out.append(STAB)
RO = pd.read_csv('results_r7_readout.csv')
L = [r"\begin{longtable}{@{}lllrrrrr@{}}", r"\caption{Ridge readouts of fixed features on deterministic data (post hoc, plan written before the analysis). Random: 100 parameter draws as at initialization. Trained: the feature parameters of the ten main runs. A constant column is added and the ridge penalty is chosen per compartment on the validation window. Errors are macro NRMSE; Network is the mean test error of the trained main runs. Interpretation rule fixed in the plan: random circuit features with a mean extrapolation error of 0.3 or more and random tanh features below 0.05 attribute the gap to the function class.}\label{s:readout}\\",
     r"\toprule Features & Model & Split & Training & Test, mean & Test, median & Test, 10\% to 90\% & Network\\\midrule\endhead"]
for _, r in RO.iterrows():
    nt = '--' if pd.isna(r.get('network_test')) else f3(r.network_test)
    L.append(f"{'Random' if r.features.startswith('random') else 'Trained'} & {r.model} & {r.split} & {r.train:.4f} & {f3(r.test)} & {f3(r.test_median)} & {f3(r.test_q10)} to {f3(r.test_q90)} & {nt}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
TW = pd.read_csv('results_r7_trw.csv')
_O = pd.concat([A.load('runs_osc'), A.load('runs_trw')]); _m = _O.groupby(['model', 'kind']).test_macro_nrmse.mean()
_TL = '; '.join(f"{m} {_m[(m, 'INT')]:.3f} and {_m[(m, 'EXT')]:.3f}" for m in ('Q', 'TR', 'TRW', 'D'))
_TL = _TL[2:]
L = [r"\begin{longtable}{@{}llrcrll@{}}", r"\caption{Positive control with TR initialized on frequencies in $[0,6\pi)$ (TRW; post hoc, plan written before the runs; ten seeds). Q$-$TRW: Holm correction over the two splits. TRW$-$TR is descriptive. Mean test NRMSE on INT and EXT: Q " + _TL + r".}\label{s:trw}\\",
     r"\toprule Split & Contrast & Difference & 95\% interval & Holm $p$ & Interval verdict & Holm verdict\\\midrule\endhead"]
for _, r in TW.iterrows():
    v = {'higher': 'Higher error', 'lower': 'Lower error', 'inconclusive': 'Inconclusive', '': 'Descriptive'}
    hv = r.holm_verdict if isinstance(r.holm_verdict, str) else ''
    L.append(f"{r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {v[r.interval_alone]} & {v[hv] if hv else 'Descriptive'}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
if os.path.exists('results_r7_curves.csv'):
    CU = pd.read_csv('results_r7_curves.csv')
    L = [r"\begin{longtable}{@{}llrrrrr@{}}", r"\caption{Training curves of the deterministic main runs, repeated with the losses recorded (post hoc, plan written before the runs). Every repeated run reproduced the stored test error to within $10^{-8}$. Loss: the training loss of the protocol, mean squared error on the scaled training targets plus ten times that at $s=0$. Medians over ten seeds. Figure S1 shows the median curves.}\label{s:curves}\\",
         r"\toprule Split & Model & Final training loss & Epoch within 1\% of final & Best epoch & Epochs & Test NRMSE\\\midrule\endhead"]
    for _, r in CU.iterrows():
        L.append(f"{r.split} & {r.model} & {r.final_loss:.2e} & {int(r.epoch_1pct)} & {int(r.best_epoch)} & {int(r.epochs)} & {f3(r.test)}\\\\")
    L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
    out.append(r"\begin{center}\includegraphics[width=\linewidth]{../figures/figS1_curves.pdf}\\[2pt]\small Figure S1. Median training loss (solid) and validation loss (dashed) over ten seeds of the deterministic main runs, logarithmic axes. Left: interpolation split; right: extrapolation split.\end{center}")
EX = _json.load(open('results_r7_exact.json'))
L = [r"\begin{longtable}{@{}llrrl@{}}", r"\caption{Exact attainment of the Pauli-path bound (post hoc, plan written before the computation). For one parameter vector with rational half-angle cosines and sines, every feature of Q and Q0 was computed in exact rational arithmetic as a polynomial in $e^{i\pi s/2}$. Bound: Pauli-path bound on the degree; Degree: highest frequency that occurred, in units of $\pi$; $|c|$: absolute value of the exact coefficient of the highest frequency, rounded for display. Every coefficient is a nonzero rational number, and the exact features agree with the floating-point circuit to $3\times10^{-15}$.}\label{s:exact}\\",
     r"\toprule Circuit & Feature & Bound & Degree & $|c|$\\\midrule\endhead"]
for name in ('Q', 'Q0'):
    for r in EX[name]:
        L.append(f"{name} & $\\langle {r['feature'][0]}_{r['feature'][1]}\\rangle$ & {r['bound']} & {r['highest_power_half']} & {r['coef_abs']:.3e}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
SE = pd.read_csv('results_r7_secondary.csv')
L = [r"\begin{longtable}{@{}lllrrrrrrr@{}}", r"\caption{Secondary outcomes of the protocol: mean training NRMSE and mean test NRMSE of every compartment, main and amendment runs (five paths per noise level).}\label{s:secondary}\\",
     r"\toprule Setting & Split & Model & Training & Test & $X$ & $B$ & $C$ & $R$ & $E$\\\midrule\endhead"]
for _, r in SE.iterrows():
    L.append(f"{SC[r.dataset]} & {r.kind} & {r.model} & {f3(r.train_macro_nrmse)} & {f3(r.test_macro_nrmse)} & " + ' & '.join(f3(r[f'test_nrmse_{k}']) for k in 'XBCRE') + r"\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
RM = pd.read_csv('results_r7_relmargin.csv')
L = [r"\begin{longtable}{@{}rlllrcrl@{}}", r"\caption{Descriptive equivalence with a relative margin (post hoc): a contrast is called equivalent when its 90\% interval lies within $\pm10\%$ of the mean test NRMSE of the comparator. The prespecified margin of $\pm0.01$ is unchanged; this table only helps to read the inconclusive contrasts.}\label{s:relmargin}\\",
     r"\toprule Paths & Setting & Split & Contrast & Difference & 90\% interval & Margin & Equivalent\\\midrule\endhead"]
for _, r in RM.iterrows():
    L.append(f"{r.paths} & {SC[r.scenario]} & {r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci90_lo)} to {f3(r.ci90_hi)} & {f3(r.margin)} & {'Yes' if r.equivalent_rel else 'No'}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
