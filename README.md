# Parameter-matched classical controls for a time-only hybrid quantum surrogate

Code, protocol, run logs and results of the article "Does the quantum feature map help? Parameter-matched classical controls for a time-only hybrid quantum surrogate of a cardiotoxicity model".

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
| `fig_r8_posctrl.py`, `figures.py` | Figures | Figures 1 to 3 |
| `make_tab_r8.py`, `make_tab_posthoc.py`, `make_supp.py`, `supp_r7_block.py`, `supp_r9_block.py`, `supp_r10_block.py` | Tables of the article and of Supplementary file 1 | Table 6, Supplementary file 1 |
| `claim_check.py` | Recomputes every number of the abstract, the results and the conclusions | `claim_table.csv` |
