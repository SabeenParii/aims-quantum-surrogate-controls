"""Check 4 of posthoc_r9_plan.txt: training-fit statistics of the deterministic main runs."""
import pandas as pd
import analysis as A

R = A.load('runs'); R = R[(R.dataset == 'det') & R.model.isin(['Q', 'Q0', 'TR', 'D'])]
T = R.groupby(['kind', 'model']).agg(train_nrmse_mean=('train_macro_nrmse', 'mean'), train_nrmse_median=('train_macro_nrmse', 'median'),
                                     train_r2_mean=('train_macro_r2', 'mean'), train_r2_median=('train_macro_r2', 'median'),
                                     runs_r2_below_099=('train_macro_r2', lambda x: int((x < 0.99).sum())), n=('train_macro_r2', 'size')).reset_index()
T.to_csv('results_r9_trainfit.csv', index=False); pd.set_option('display.width', 200); print(T.round(5).to_string(index=False))
