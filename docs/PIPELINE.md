# How the code works: from raw records to the article

A reading guide to the repository, in the order the steps run. Details are in the
scripts' own docstrings and the folder READMEs.

```
 1  Raw register extracts (secure platform)
        │  data_processing/                 one record file per source
        ▼
 2  Cohort and outcome label                 cohort_selection.py
        ▼
 3  Five folds (train / validation / test)   make_split.py, make_folds.py
        ▼
 4  Model inputs:  STraTS records (strats/data.py)  |  baselines' summaries (baselines/make_features.py)
        ▼
 5  Hyperparameter search (Optuna, validation average precision, folds 1-3)
        ▼
 6  Top-3 check on all folds, selected setting, final models
        ▼
 7  Evaluation on the test folds             analysis/calibration_dca.py and others
        ▼
 8  Ablation ladder, interpretability, agreement of the models
        ▼
 9  Tables and figures
```

`scripts/01_features.sh` to `scripts/05_evaluation.sh` run steps 4 to 8 in order.

Everything learned from data (fill values, scaling, absence-record times, model
parameters, hyperparameters) uses the training and validation children of a fold only.
The test children are used only for the reported results.

## 1 · Raw records (`data_processing/`)

Every source becomes a list of records (child, day since birth, variable, value):

| Source | Script(s) | Variable |
|---|---|---|
| Child information (birth weight, Apgar, gender, gestational age …) | `child_info.py`, `child_info_to_triplets.py` | time-fixed covariates (`_demog`) |
| Diagnoses (ICD-10, three characters) | `diagnoses_to_triplets.py` | `<code>_diagnosis` = 1 |
| Child medication (three hospital systems) | `combine_child_medication.py`, `child_medication.py`, `child_medication_to_triplets.py` | `<ATC group>_childmed` = daily dose per kg |
| Maternal medication during pregnancy | `maternal_medication.py`, `maternal_medication_to_triplets.py` | `<ATC group>_mom` = 1 |
| Laboratory results | `lab_results.py`, `lab_to_triplets.py` (Spark) | `<test>_lab` = value |
| Growth (height, weight, BMI) | `growth.py`, `growth_to_triplets.py` | `_growth` |
| Days on each ward | `hospital_days.py` | `<ward>_ward` |

The outcome-defining diagnoses (G80, G40, F70–F73, F78–F79, F84, H53.0–H53.4,
H54.0–H54.7, H90) are found by `outcome_records.py` and are never model inputs.
`combine_triplets.py` merges the sources and drops records after a child's first outcome
record. All steps: `bash data_processing/run_all.sh <output_dir> --with-lab`
(table in `data_processing/README.md`).

## 2 · Cohort and outcome (`cohort_selection.py`)

- Children with a birth weight (or a first weight by day 16), a record after day 90 in any
  source, and follow-up to age 7 years and 100 days.
- Outcome: a first outcome record between day 91 and age 7; a first record after age 7
  counts as no outcome. A child whose first outcome record is by day 91 is removed.
- Inputs: records from the first 90 days of life.

Result: 17,970 children, 1,022 (5.7%) with the adverse outcome (Fig 1,
`analysis/cohort_flow_figure.py`).

## 3 · Folds (`make_split.py`, `make_folds.py`)

Five folds, each with training (60%), validation (20%) and test (20%) children; every
child is in one test set. Variables with fewer than 20 training records are dropped.

## 4 · Model inputs

Both model families get the same information in different forms.

| | STraTS (`strats/data.py`) | Baselines (`baselines/make_features.py`) |
|---|---|---|
| Form | the records (time, variable, value) | one summary per variable: maximum, sum, minimum or last value |
| Never recorded (diagnosis, medication, ward, qualitative laboratory test) | one absence record, value 0, at the variable's median time (maternal medication: mid-gestation) | 0 |
| Quantitative laboratory test not measured | no record | training mean or median (chosen in the search) |
| Missing time-fixed covariates | `strats/covariates.py`: Apgar scores filled from the training children by rules; "not recorded" flags for head circumference and birth length; other covariates the training mean | the same rules |

## 5 · Hyperparameter search

| Model | Script | Trials | Searched |
|---|---|---|---|
| STraTS without / with pretraining | `strats/optuna_search.py search --arm plain / pretrained` | 20 | hidden size, layers, heads, dropout, learning rate, weight decay (`strats/README.md`) |
| STraTS, ablation ladder rungs 2 and 3 | `strats/optuna_search.py search --arm plain --rung <input>` | 20 | as STraTS |
| LR, RF, XGBoost | `baselines/optuna_tune.py` | 40 | model parameters and mean/median imputation (`baselines/optuna_tune.py`) |

Optuna TPE sampler, no pruning. A trial is trained on the training children of folds
1-3 and scored by its mean validation average precision (reported as AUPRC). A STraTS
training that breaks down (`diverged.json`) scores 0.

## 6 · Selection and final models

1. The 3 best settings of the search are also trained on folds 4-5; the one with the
   highest 5-fold mean validation average precision is selected (`selected.json`,
   `confirm.json`). Same rule for every model.
2. STraTS: the selected setting on 5 folds × 3 runs (`optuna_search.py final`); in each
   fold the run with the median validation average precision is analysed
   (`analysis/select_runs.py --metric ap`).
3. Baselines (`baselines/retrain.py --select ap`): the selected setting in each fold;
   random forest and XGBoost with 3 seeds (median run kept), logistic regression once.

## 7 · Evaluation (`scripts/05_evaluation.sh`)

- Test AUPRC (average precision) and AUROC, mean over the five test folds.
- Paired bootstrap, 5,000 replicates: the test children of each fold are resampled, with
  the same draw for every model; 95% CI from the 2.5th and 97.5th percentiles; two-sided
  p-values; Benjamini–Hochberg adjustment over the six model pairs (`si_from_exports.py
  differences`).
- Calibration and decision curves: each fold's test predictions are recalibrated by Platt
  scaling fitted on that fold's validation children, then pooled.
- Outcome subtypes and subgroups (`outcome_subtype_sensitivity.py`): the saved test
  predictions re-scored, nothing retrained; children with another subtype removed, not
  counted as children without the outcome. Each child has the subtype of their first
  outcome record; with `--membership any`, every subtype recorded by age seven
  (`outcome_subtypes_by_age7.py`, S8 Table). Without the children whose outcome rests only on
  H53.0–H53.4 or H90.0–H90.2: `sensory_codes.py` (S9 Table).
- The models on the time-fixed covariates only (LR, RF and XGBoost): `covariates/`.

## 8 · Further analyses (`scripts/04_interpretability.sh`)

**Ablation ladder** (Table 4, S1 Text): each rung changes one thing, and every rung has its own
hyperparameter search.

| Rung | Model | Input | Made by |
|---|---|---|---|
| 0 | LR, RF | time-fixed covariates only | `03_baselines.sh` (`$LB/cov`) |
| 1 | LR, RF | one summary per variable | `03_baselines.sh` (`$B`) |
| 1b | LR, RF | summaries over days 0–30 and the rest | `03_baselines.sh` (`$LB/tw`) |
| 2 | STraTS | the rung-1 summaries as records at time 0 | `02_strats.sh plain` (`--rung summaries_filled`) |
| 3 | STraTS | records and absence records, all at time 0 | `02_strats.sh plain` (`--rung records_absent_time0`) |
| 4 | STraTS | records and absence records with their times | `02_strats.sh plain` |
| 5 | STraTS | rung 4 with pretraining | `02_strats.sh pretrained` |

**Interpretability**, the same measures for STraTS and logistic regression
(`baselines/importance.py`):

| Measure | Script | Question |
|---|---|---|
| Perturbation importance | `ablation.py` → `global_effects.py` | how much does test AUPRC drop without the variable? |
| LOO attribution | `loo_attribution.py` → `loo_report.py` | how much does each child's prediction change without it? |
| Value effects | `value_effects.py` → `value_effects_report.py` | how does the prediction change across the variable's values? |
| Between the models | `model_agreement.py` | rank correlation, top-20 overlap, direction |
| Rankings between splits, models and methods | `ranking_agreement.py` | Spearman and weighted rank correlation (Kendall's tau, the top ranks count most), top-20 overlap: the numbers in the Results |

Also: head decomposition of STraTS into time-fixed and time-dependent parts
(`head_decomposition.py`, S3 Text) and the event sequence representations
(`embeddings.py`, `embedding_plot.py`, S3 Fig).

## 9 · Tables and figures

| Article | Script | Input |
|---|---|---|
| Fig 1 | `analysis/cohort_flow_figure.py` | cohort counts (in the script) |
| Table 1; S2 Table | `analysis/variable_summary.py` | a fold file copied by `analysis/birth_ranges.py write` |
| Table 3 | `analysis/calibration_dca.py` | `05_evaluation.sh`: `main/`, `covariates/` |
| Table 4; S1 Text | `analysis/calibration_dca.py` | `05_evaluation.sh`: `ladder/` |
| Table 5 | `analysis/outcome_subtype_sensitivity.py` | `05_evaluation.sh`: `subtypes/` |
| Fig 2 | `analysis/pr_roc_curves.py` | `05_evaluation.sh`: `curves/` |
| Fig 3 | `figures/make_fig3.py` | `04_interpretability.sh` output (drawn at its end) |
| Figs 4 and 5 | `figures/make_fig4_fig5.py` | `04_interpretability.sh` output (drawn at its end) |
| Fig 6 | `analysis/flag_overlap.py` | `05_evaluation.sh`: `flag_overlap/` |
| S1, S2 Fig; S5–S7 Tables | `analysis/si_from_exports.py` | `05_evaluation.sh` and `04_interpretability.sh` output |
| S3 Fig | `analysis/embedding_plot.py` | `04_interpretability.sh`: `embedding_plot_f1/` |
| S4 Table | the selected settings | `selected.json` of each search, `confirm.json` of the baselines |
| S8 Table | `analysis/outcome_subtype_sensitivity.py --membership any` | `05_evaluation.sh`: `subtypes_any/` |
| S9 Table | `analysis/sensory_codes.py`, `outcome_subtype_sensitivity.py` | `05_evaluation.sh`: `sensory_counts/`, `sensory/` |
| S3 Text | `analysis/calibration_dca.py` | `04_interpretability.sh`: `boot_decomp_platt/` |

Figures are saved as PDF and TIFF by `analysis/figures.py`.
