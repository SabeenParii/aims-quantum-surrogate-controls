# ---- tables S30 to S33 (posthoc_r10_plan.txt: sharpness of Proposition 3.4(ii), deterministic data with selection by training loss,
# readouts and fixed-basis fits with the penalty chosen without the validation window)
SH = pd.read_csv('results_r10_sharp.csv')
L = [r"\begin{longtable}{@{}rrrr@{}}", r"\caption{Sharpness of Proposition 3.4(ii) (post hoc, plan written before the computation). Largest value at $s=1$ of a trigonometric polynomial of degree $d$ in $s$, period 2, bounded by one on 2,001 equally spaced points of $[0,0.7]$, computed by linear programming, and the value $T_{2d}(\rho(1))$ of the proposition.}\label{s:sharp}\\",
     r"\toprule Degree $d$ & Linear program & $T_{2d}(\rho(1))$ & Ratio\\\midrule\endhead"]
for _, r in SH.iterrows():
    L.append(f"{int(r.degree)} & {r.lp_max:.6g} & {r.chebyshev_bound:.6g} & {r.ratio:.6f}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))

if os.path.exists('results_r10_detsel.csv'):
    DS = pd.read_csv('results_r10_detsel.csv'); DL = pd.read_csv('results_r10_detsel_levels.csv')
    L = [r"\begin{longtable}{@{}llrcrll@{}}", r"\caption{Deterministic main data with the weights, the learning-rate halving and the early stopping driven by the training loss instead of the validation loss (post hoc, plan written before the runs; ten seeds per model and split, 80 runs). Holm $p$ adjusted over the three contrasts of a split. Below: mean test NRMSE with the validation selection of the main runs and with the training-loss selection, mean training $R^2$, median best epoch and the number of runs that reached the cap of 5,000 epochs.}\label{s:detsel}\\",
         r"\toprule Split & Contrast & Difference & 95\% interval & Holm $p$ & Interval verdict & Holm verdict\\\midrule\endhead"]
    for _, r in DS.iterrows():
        L.append(f"{r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {V6[r.interval_verdict]} & {V6[r.holm_verdict]}\\\\")
    L.append(r"\midrule Split & Model & Validation & Training loss & Training $R^2$ & Best epoch & At cap\\\midrule")
    for _, r in DL.iterrows():
        L.append(f"{r.kind} & {r.model} & {f3(r.test_val)} & {f3(r.test)} & {r.train_r2:.4f} & {int(r.best_epoch)} & {int(r.at_cap)}\\\\")
    L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))

RG = pd.read_csv('results_r10_readout_gcv.csv')
L = [r"\begin{longtable}{@{}lllllrrrr@{}}", r"\caption{Ridge readouts of fixed features with the penalty chosen per compartment on the validation window, as in Table S20, or on the training points alone by generalized cross-validation (GCV) or leave-one-out cross-validation (LOO) (post hoc, plan written before the analysis). Random: 100 draws as at initialization; trained: the ten deterministic main runs. Test NRMSE.}\label{s:gcv}\\",
     r"\toprule Features & Model & Split & Penalty & Training & Test, mean & Median & 10\% to 90\%\\\midrule\endhead"]
for _, r in RG.iterrows():
    L.append(f"{'Random' if r.features.startswith('random') else 'Trained'} & {r.model} & {r.split} & {r.criterion if r.criterion != 'validation' else 'Validation'} & {r.train:.4f} & {f3(r.test)} & {f3(r.test_median)} & {f3(r.test_q10)} to {f3(r.test_q90)}\\\\")
L[2] = L[2].replace('Features & Model & Split & Penalty', 'Features & Model & Split & Penalty')
L[0] = r"\begin{longtable}{@{}llllrrrl@{}}"
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))

FG = pd.read_csv('results_r10_fit_gcv.csv')
L = [r"\begin{longtable}{@{}llrrr@{}}", r"\caption{Ridge fits of the deterministic trajectories in fixed bases on the extrapolation split, as in Table S13, with the penalty chosen on the validation window or on the training points alone by GCV or LOO (post hoc, plan written before the analysis).}\label{s:fitgcv}\\",
     r"\toprule Basis & Penalty & Training & Extrapolation & Extrapolation, $E$\\\midrule\endhead"]
for _, r in FG.iterrows():
    L.append(f"{r.basis} & {r.criterion if r.criterion != 'validation' else 'Validation'} & {r.train:.4f} & {f3(r.extrap)} & {f3(r.extrap_E)}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
