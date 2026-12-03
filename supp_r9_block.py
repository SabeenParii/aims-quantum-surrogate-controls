# ---- tables S26 to S29 (posthoc_r9_plan.txt: amplification, training fit, readouts in the positive control, selection by training loss)
def sci(x):
    if x < 1000: return f"{x:.1f}" if x < 100 else f"{x:.0f}"
    m, e = f"{x:.1e}".split('e'); return f"${m}\\times10^{{{int(e)}}}$"
AM = pd.read_csv('results_r9_amplify.csv')
L = [r"\begin{longtable}{@{}llrrrrr@{}}", r"\caption{Amplification constant $A(s)$ of the feature spans on the extrapolation split, deterministic data (post hoc, plan written before the analysis). $A(s)$ is the largest value at $s$ of a combination of the features and a constant that stays within $\pm1$ at every training point, computed by linear programming after the span was reduced to its numerical rank by a singular value decomposition with relative tolerance $10^{-6}$, $10^{-9}$ or $10^{-12}$. Random: 100 draws as at initialization; trained: the ten main runs. Medians over draws or runs. The reduction was added after a first run, because the linear program failed for nearly collinear spans. The span of Q0 equals that of the trigonometric polynomials of degree three, so its values do not depend on the draw.}\label{s:amplify}\\",
     r"\toprule Features & Model & $A(1)$, $10^{-6}$ & $A(1)$, $10^{-9}$ & $A(1)$, $10^{-12}$ & $A(0.8)$, $10^{-9}$ & Rank, $10^{-9}$\\\midrule\endhead"]
for _, r in AM.iterrows():
    nm = {'line in s': 'Line in $s$', 'trig degree 3': 'Trigonometric, degree 3', 'trig degree 15': 'Trigonometric, degree 15'}.get(r.model, r.model)
    L.append(f"{r.features.capitalize()} & {nm} & {sci(r['A1_median_1e-06'])} & {sci(r['A1_median_1e-09'])} & {sci(r['A1_median_1e-12'])} & {sci(r['A08_median_1e-09'])} & {r['rank_median_1e-09']:g}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))

TF = pd.read_csv('results_r9_trainfit.csv')
L = [r"\begin{longtable}{@{}llrrrrr@{}}", r"\caption{Training fit of the deterministic main runs (post hoc, plan written before the analysis; no new runs). Training macro NRMSE and $R^2$ over ten seeds, and the number of runs with a training $R^2$ below 0.99.}\label{s:trainfit}\\",
     r"\toprule Split & Model & NRMSE, mean & NRMSE, median & $R^2$, mean & $R^2$, median & Runs below 0.99\\\midrule\endhead"]
for _, r in TF.iterrows():
    L.append(f"{r.kind} & {r.model} & {r.train_nrmse_mean:.4f} & {r.train_nrmse_median:.4f} & {r.train_r2_mean:.4f} & {r.train_r2_median:.4f} & {int(r.runs_r2_below_099)}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))

OR = pd.read_csv('results_r9_osc_readout.csv')
f4 = lambda x: '--' if pd.isna(x) else f"{x:.4f}".replace('-', '$-$')
L = [r"\begin{longtable}{@{}lllrrrr@{}}", r"\caption{Ridge readouts in the positive control (post hoc, plan written before the analysis; no new runs). Random: 100 draws as at initialization, TRW initialized as in Table S21; trained: the feature parameters of the ten forced runs. Oracle: the columns 1, $\cos 4\pi s$ and $\sin 4\pi s$ at the forcing frequency. Errors are macro NRMSE, means over draws or runs. Network: mean test NRMSE and mean training $R^2$ of the trained forced runs.}\label{s:oscread}\\",
     r"\toprule Features & Model & Split & Training & Test & Network test & Network training $R^2$\\\midrule\endhead"]
for _, r in OR.iterrows():
    nm = 'Oracle' if r.features == 'oracle' else r.model
    L.append(f"{r.features.capitalize()} & {nm if r.features != 'oracle' else '1, $\\cos 4\\pi s$, $\\sin 4\\pi s$'} & {r.split} & {f4(r.train)} & {f4(r.test)} & {f4(r.network_test)} & {f4(r.network_train_r2)}\\\\")
L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))

if os.path.exists('results_r9_trainsel.csv'):
    TS = pd.read_csv('results_r9_trainsel.csv'); TL = pd.read_csv('results_r9_trainsel_levels.csv')
    L = [r"\begin{longtable}{@{}llrcrll@{}}", r"\caption{Positive control with the weights, the learning-rate halving and the early stopping driven by the training loss instead of the validation loss (post hoc, plan written before the runs; ten seeds per model and split, 100 runs). Holm $p$ adjusted over the four contrasts of a split. Every run reached the cap of 5,000 epochs with its training loss still falling.}\label{s:trainsel}\\",
         r"\toprule Split & Contrast & Difference & 95\% interval & Holm $p$ & Interval verdict & Holm verdict\\\midrule\endhead"]
    for _, r in TS.iterrows():
        L.append(f"{r.split} & {r.contrast.replace(' - ', '$-$')} & {f3(r['diff'])} & {f3(r.ci_lo)} to {f3(r.ci_hi)} & {pp(r.p_holm)} & {V6[r.interval_verdict]} & {V6[r.holm_verdict]}\\\\")
    L.append(r"\midrule\multicolumn{6}{@{}l}{Mean test NRMSE (mean training $R^2$; median best epoch)}\\")
    for _, r in TL.iterrows():
        L.append(f"{r.kind} & {r.model} & {f3(r.test)} & \\multicolumn{{3}}{{l}}{{({r.train_r2:.3f}; {int(r.best_epoch)})}}\\\\")
    L.append(r"\bottomrule\end{longtable}"); out.append('\n'.join(L))
