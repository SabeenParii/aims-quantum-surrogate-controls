# Parameter-matched classical controls for a time-only hybrid quantum surrogate

This repository holds the protocol, the dated amendment, the post hoc plans, the code, the run logs and all results of the study "Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum surrogate of a cardiotoxicity model". All data are simulated; no patient data are used.

## Order of events

The commit history shows when each part was fixed. Commit times are set by the committer; the run logs list every run in order with its duration.

| Commit | Time (UTC+8) | Content |
|---|---|---|
| 1524752 | 1 Dec 2026, 00:07 | Protocol and models, before any run |
| 2ec4571 | 1 Dec 2026, 01:34 | Prespecified analysis results (480 runs) |
| fe82975 | 1 Dec 2026, 02:08 | Amendment 1 (exact published circuit QF, QF0), before its runs |
| 8d4cc23 | 1 Dec 2026, 04:39 | Earlier conjunctive decision rule, fixed after the results (now a sensitivity analysis) |
| ace0a98 | 2 Dec 2026, 02:51 | Plan: 20 sample paths per noise level, before its runs |
| 47eaec3 | 2 Dec 2026, 15:31 | Plan: trainable input scaling, before its runs |
| 95e705d | 2 Dec 2026, 21:13 | Plans: longer training and positive control, before their runs |
| de8c5c1 | 2 Dec 2026, 23:05 | Plan: feature readouts, training curves, wider TR initialization, exact attainment, before these analyses and runs |
| bdb9e21 | 3 Dec 2026, 02:47 | Plan: amplification of feature spans, readouts and selection by training loss in the positive control, training-fit statistics, before these analyses and runs |
| 9903d43 | 3 Dec 2026, 15:05 | Plan: selection by training loss on the deterministic data, readouts without the validation window, sharpness of the amplification bound, before these analyses and runs |

The full development history, including these commits, is an ancestor of the current `main`. Version 1.0.0 on Zenodo holds the state of 2 December 2026, 02:15, version 1.1.0 the state of commit 440fdba version 1.2.0 that of commit 69e8add, version 1.3.0 that of commit ad91ee1, version 1.4.0 adds the exact certificate for Corollary 2.2 (`certificate_cor22.py`, `results_r11_certificate.txt`), version 1.5.0 adds the claims of the final article to `claim_check.py`, Figure 2 without the margin band in panel (b) and the final supplementary files, and version 1.6.0 adds further claims to `claim_check.py`, colours of Figure 1 that colour-blind readers can tell apart, larger rings in Figure 2 and the final Supplementary file 1. Version 1.7.0 adds the final Supplementary file 1, which now also holds the proofs, six tables, two figures and longer passages moved from the main text to keep the article to 18 pages. Version 1.8.0 adds the checks of `posthoc_r17_plan.txt` (published learning-rate patience, extrapolation curves, conditioning of the features and training fit of every model), the proof of the sharp extrapolation bound now given in the article, and the final supplementary files. Version 1.9.0 adds the checks of `posthoc_r18_plan.txt` (noisy data without nearly constant fits, effective Fourier spectrum of trained features; item 1, selection on noisy data, was withdrawn before its analysis and its 26 completed runs in `runs_noisysel/` are kept unanalysed), the re-runs of Q0 and QF0 for the six panels of Figure 3, and the final supplementary files. The plan was written and committed in the working repository before its analyses; `posthoc_r18_plan_history.txt` reproduces those commits with their times and changes. Version 1.9.0 matches the submitted article.

## Protocol documents

| File | Content | Written |
|---|---|---|
| `protocol.txt` | Protocol of the main study | before any run (commit 1524752) |
| `protocol_amendment1.txt` | Amendment: exact published circuit QF and QF0 | before its runs (commit fe82975) |
| `posthoc_paths20_plan.txt` | 20 sample paths per noise level | before its runs |
| `posthoc_scaling_plan.txt` | Trainable input scaling QS | before its runs |
| `posthoc_longtrain_plan.txt` | Longer training | before its runs |
| `posthoc_oscillation_plan.txt` | Positive control on the forced model | before its runs |
| `posthoc_r7_plan.txt` | Feature readouts, training curves, TRW, exact attainment | before these analyses and runs |
| `posthoc_r9_plan.txt` | Amplification of feature spans, readouts and selection by training loss in the positive control, training-fit statistics | before these analyses and runs (commit bdb9e21) |
| `posthoc_r10_plan.txt` | Selection by training loss on the deterministic data, readouts without the validation window, sharpness of the amplification bound | before these analyses and runs (commit 9903d43) |
| `posthoc_r17_plan.txt` | Published learning-rate patience of 75, extrapolation curves, conditioning of the features, training fit of every model | before the patience runs, after the curve re-runs had started; committed with its results |
| `posthoc_r18_plan.txt` | Noisy data without nearly constant fits; effective spectrum of trained features; item 1 (selection on noisy data) withdrawn before its analysis | before its analyses, in the working repository (see `posthoc_r18_plan_history.txt`); public with version 1.9.0 |
| `verdict_holm.py` | Earlier conjunctive decision rule, now a sensitivity analysis | after the main results (commit 8d4cc23) |

The post hoc plans call the conjunctive rule "the rule of the article". The decision rules of the article are those of the protocol (Section 4.4 of the article).

## Run logs

`log*.txt` list every run in order with its error, number of epochs and duration. They are part of the archived version on Zenodo, so the order of the runs can be checked against the commit history.

## Scripts and where their results appear in the article

Script names with "review" and a number refer to rounds of internal checks made before submission, not to journal reviews.

| Script | Purpose | Article |
|---|---|---|
| `experiment.py`, `hqnn.py`, `fastq.py`, `fastqf.py`, `fastqs.py` | Data, models and training | Sections 2 to 4 |
| `analysis.py`, `analysis_amend1.py` | Prespecified and amendment contrasts | Tables 5 and 6, Figure 2 |
| `spectrum.py`, `pauli_path_bound.py` | Light-cone and Pauli-path degree bounds | Corollary 3.2, Proposition 3.3 |
| `exact_attainment.py` | Exact attainment of the Pauli-path bound | Proposition 3.3, Table S23 |
| `analysis_review6_moments.py`, `analysis_r8_abscissa.py` | Moments of the stochastic model | Proposition 2.1, Corollary 2.2 |
| `exp_extra.py`, `analysis_extra.py` | Linear layer L, second initial state | Table 7, Table S5 |
| `exp_review2.py`, `analysis_review2.py`, `analysis_review2_runs.py` | TRF, linear output, learning rate per model, scoring target | Table 7, Tables S6 to S9 |
| `analysis_review3.py`, `analysis_review4_stats.py`, `analysis_review5.py`, `analysis_review6.py` | Sign-flip test, detectable differences, statistical methods, inverted p-values | Section 4.4, Tables S4, S10, S11, S19 |
| `analysis_review4_fit.py` | Ridge fits in fixed bases | Table 8, Table S13 |
| `exp_paths20.py`, `analysis_paths20.py` | 20 sample paths per noise level | Section 5.3, Table S14 |
| `exp_scaling.py`, `analysis_scaling.py` | Trainable input scaling QS | Table 7, Table S16 |
| `exp_oscillation.py`, `exp_longtrain.py`, `analysis_r6_checks.py` | Positive control and longer training | Section 5.3, Tables S17 and S18 |
| `analysis_r7_readout.py` | Ridge readouts of fixed features | Section 6.1, Table S20 |
| `exp_r7_trw.py`, `analysis_r7_trw.py` | Positive control with wider TR initialization | Section 5.3, Table S21 |
| `exp_r7_curves.py`, `analysis_r7_curves.py` | Training curves | Section 6.1, Table S22, Figure S1 |
| `analysis_r7_secondary.py` | Secondary outcomes, relative margin | Tables S24 and S25 |
| `analysis_r9_amplify.py` | Amplification constants of the feature spans | Section 3.4, Table S26 |
| `analysis_r9_trainfit.py` | Training-fit statistics of the main runs | Section 6.1, Table S27 |
| `analysis_r9_osc_readout.py` | Readouts and oracle on the forced model | Section 5.3, Table S28 |
| `exp_r9_trainsel.py`, `analysis_r9_trainsel.py` | Positive control with selection by training loss | Section 5.3, Table S29 |
| `exp_r10_detsel.py`, `analysis_r10_detsel.py` | Deterministic data with selection by training loss | Section 5.3, Table S31 |
| `analysis_r10_readout_gcv.py` | Readouts and fixed-basis fits with GCV and LOO penalties | Section 6.1, Tables S32 and S33 |
| `analysis_r10_sharp.py` | Sharpness of Proposition 3.4(ii) by linear programming | Section 3.4, Table S30 |
| `exp_r17_pat75.py`, `analysis_r17_pat75.py` | Deterministic runs with the published patience of 75 | Table 5, Table S36 |
| `exp_r17_curves.py`, `fig_r17_curves.py` | Re-runs that record the predictions (Q, Q0, QF, QF0, TR, D); extrapolation curves | Figure 3 |
| `analysis_r17.py`, `make_supp_r17.py` | Training $R^2$ of every model, conditioning of the features; supplementary tables | Tables S34 to S36 |
| `exp_r18_noisysel.py` | Withdrawn item 1: runs kept unanalysed (`runs_noisysel/`) | none |
| `analysis_r18.py`, `make_supp_r18.py` | Noisy data without nearly constant fits; effective spectrum | Tables S37 and S38 |
| `fig_r8_posctrl.py`, `figures.py` | Figures | Figures 1 to 3 |
| `make_tab_r8.py`, `make_tab_posthoc.py`, `make_supp.py`, `supp_r7_block.py`, `supp_r9_block.py`, `supp_r10_block.py` | Tables of the article and of Supplementary file 1 | Table 5, Supplementary file 1 |
| `claim_check.py` | Recomputes every number of the abstract, the results and the conclusions | `claim_table.csv` |

## Reproducing

Python 3 with numpy, scipy, pandas and matplotlib. All runs are CPU only.

```
python experiment.py 0 1            # prespecified runs (part 0 of 1)
python experiment.py 0 1 amend1     # amendment runs
python analysis.py
python analysis_amend1.py
python figures.py
python claim_check.py               # prints ALL HOLD when every claim matches the result files
```

The supplementary files of the article are in `supplementary/`.

## License

MIT.
