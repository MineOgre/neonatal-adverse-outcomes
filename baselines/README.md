# Baseline models

Logistic regression, random forest and XGBoost on one row per child. Run from the
repository root; `scripts/03_baselines.sh` gives the commands used.

| Step | Script | Output |
|---|---|---|
| 1 | `python baselines/make_features.py <features_dir> [--covariates-only \| --two-window]` | `imputed_data_90_days_<fold>_<mean\|median>.h5` |
| 2 | `python baselines/optuna_tune.py <lr\|rf\|xgb> <features_dir> <out_dir> --trials 40` | `<out_dir>/optuna_<model>/` (trials, selected setting), `<out_dir>/experiment_results*_V3/` (the selected setting per fold) |
| 3 | `python baselines/retrain.py <out_dir> <features_dir> <out_dir>/retrain --select ap` | per fold and model: metrics (`.json`), test predictions (`_predictions.csv`), model (`_model.joblib`); `index.json` |
| - | `python baselines/importance.py <out_dir>/retrain <features_dir> <new_dir> --model lr --variables ...` | perturbation importance, LOO attribution and value effects of logistic regression, in the files of the STraTS analyses |

**Features** (`make_features.py`): one summary per variable over the first 90 days:
maternal medication and diagnoses the maximum (1 if ever recorded), child medication and
ward stays the sum over the days, six laboratory tests the maximum and two the minimum,
all other variables the last value. A diagnosis, medication, ward stay or qualitative
laboratory test the child does not have is 0; other missing values get the training mean
or median (a choice in the search); every column is standardised with the training mean
and SD. Missing time-fixed covariates are filled as for STraTS (`strats/covariates.py`).
`--covariates-only` keeps the time-fixed covariates (ablation ladder rung 0);
`--two-window` summarises the time-varying variables over days 0-30 and over the rest of
the window (rung 1b).

**Search** (`optuna_tune.py`): Optuna TPE sampler (seed 42), no pruning, 40 trials; a trial
is one setting, the imputation included, fitted on the training children of folds 1-3 and
scored by its mean validation average precision. The 3 best settings are also fitted on
folds 4-5, and the one with the highest 5-fold mean is selected. The same rule as for
STraTS.

**Final models** (`retrain.py --select ap`): the selected setting fitted on the training
children of each fold; random forest and XGBoost with 3 seeds, keeping the run with the
median validation average precision; logistic regression once (seed 42). The decision
threshold maximises F1 on the validation children. Test predictions of every fold are
written for the analyses.
