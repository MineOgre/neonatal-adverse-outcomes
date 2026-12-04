# Analyses

Evaluation, interpretability, cohort tables and figures. Each script describes its input,
output and options at the top, and refuses to write into an existing output folder. Only
aggregate files are meant to leave the secure platform; scripts that write child-level
files (predictions, per-child effects) say so. `scripts/04_interpretability.sh` and
`scripts/05_evaluation.sh` give the commands used.

## STraTS, one trained run at a time

| Script | Output |
|---|---|
| `ablation.py` | perturbation importance: test performance after removing each variable, data source and covariate |
| `loo_attribution.py` | leave-one-out (LOO) attribution: change in each child's prediction without each variable |
| `value_effects.py` | value-dependent effects of selected variables |
| `head_decomposition.py` | the prediction split into its time-fixed and time-dependent parts |
| `embeddings.py` | event sequence representations of the test children |
| `common.py` | shared: load a trained run, predict for children |

## Over runs and models

| Script | Output |
|---|---|
| `select_runs.py` | the run analysed in each fold: median validation average precision of the three runs |
| `global_effects.py` | importance over the folds, shortlist for the value effects |
| `loo_report.py` | LOO summary and figures |
| `value_effects_report.py` | value effects over the folds |
| `model_agreement.py` | agreement of logistic regression and STraTS (rank correlation, top-20 overlap, direction) |
| `ranking_agreement.py` | agreement of the importance rankings between the splits, the two models and the two methods (Spearman and weighted Kendall's tau, top-20 overlap; the numbers in the Results) |
| `lr_coefficients.py` | coefficients of the selected logistic regression per fold |
| `calibration_dca.py` | test AUPRC/AUROC per fold, paired bootstrap, pooled estimates, calibration (Platt), decision curves |
| `pr_roc_curves.py` | mean precision-recall and ROC curves over the test folds |
| `flag_overlap.py` | whether two models flag the same children |
| `outcome_subtype_sensitivity.py` | each outcome subtype alone and left out; subgroups by route into the cohort |
| `outcome_subtypes_by_age7.py` | every outcome subtype recorded by age seven for each child with the outcome (input of S8 Table) |
| `sensory_codes.py` | visual and hearing codes of the children with the outcome; the children whose outcome rests only on H53.0-H53.4 or H90.0-H90.2 (S9 Table) |

## Cohort and data

| Script | Output |
|---|---|
| `cohort_description.py` | entry routes, gestational age, timing of the first adverse outcome, model inputs, missing covariates; a private per-child subtype file for `outcome_subtype_sensitivity.py` |
| `birth_ranges.py` | implausible birth measurements: counts, and a copy of the fold files with birth weights in kilograms converted and other out-of-range birth measurements removed (input of `variable_summary.py`) |
| `variable_summary.py` | dataset variable summary by outcome group (main table and S2 Table) |
| `code_names.py` | official names of the ICD-10 and ATC codes among the variables (sends only the codes to the WHO browsers) |

## Figures and SI tables (from aggregate files)

| Script | Output |
|---|---|
| `cohort_flow_figure.py` | Fig 1 |
| `pr_roc_curves.py` | Fig 2 |
| `../figures/make_fig3.py` | Fig 3 |
| `../figures/make_fig4_fig5.py` | Figs 4 and 5 |
| `flag_overlap.py` | Fig 6 |
| `si_from_exports.py` | S1 and S2 Fig, S5-S7 Tables |
| `embedding_plot.py` | S3 Fig |
| `figures.py` | shared style; saves PDF and TIFF to the PLOS requirements (Arial from `NEO_FONT_DIR` if not installed) |

`variable_labels.csv` and `code_names.csv` hold the display names of variables and codes.
Counts below 3 are shown as "<3" in every table.
