# Predicting long-term adverse outcomes in neonates at risk

Code for the study "Predicting long-term adverse outcomes in neonates at risk". The study
predicts any major neurodevelopmental or sensory adverse outcome by age seven (cerebral palsy,
epilepsy, intellectual disability, autism spectrum disorder, visual or hearing impairment) from the
electronic health records of the first 90 days of life. It compares a transformer for
irregularly sampled clinical time series, STraTS, with logistic regression, random forest
and XGBoost.

The repository holds all code from the raw register extracts to the tables and figures. It
holds no data, no trained models and no results.

## Data

The data are individual-level patient records of Helsinki University Hospital (HUS) and
cannot be shared under Finnish data protection legislation and the EU General Data
Protection Regulation. Qualified researchers may apply for access to equivalent data
through the HUS Data Service
(<https://www.hus.fi/en/research-and-education/tutkijan-palvelut/data-services>); studies
combining HUS data with data from other controllers need a permit from Findata
(<https://findata.fi/en/>).

The code therefore runs as is only on the secure platform that holds the data. The tests
(`tests/`) run the training and analysis code on made-up data, so the code can be checked
anywhere.

## Layout

| Folder | Content |
|---|---|
| `data_processing/` | raw register extracts to the model-ready dataset (child, day, variable, value); cohort, outcome label, five folds |
| `strats/` | STraTS: model, data, training, hyperparameter search |
| `baselines/` | logistic regression, random forest, XGBoost: features, search, final models, variable importance |
| `analysis/` | evaluation, interpretability, cohort tables, figures |
| `figures/` | Figs 3-5 of the article, from the interpretability outputs |
| `scripts/` | the steps behind the reported results, in the order they were run |
| `tests/` | checks on made-up data |
| `docs/PIPELINE.md` | how the steps fit together, and which script makes which table and figure |

Each folder has a README; each script describes its input, output and options at the top.

## Running

From the repository root, on the platform that holds the data:

```bash
bash data_processing/run_all.sh <new_output_dir> --with-lab    # dataset (Spark for the laboratory steps)
export D=<new_output_dir>/prep_dataset/processed                # the dataset folder used below
bash scripts/01_features.sh                                     # baselines' features
bash scripts/02_strats.sh plain                                 # STraTS without pretraining (+ ablation ladder rungs 2-3)
bash scripts/02_strats.sh pretrained                            # STraTS with pretraining
bash scripts/03_baselines.sh                                    # LR, RF, XGBoost (+ ladder rungs 0 and 1b)
bash scripts/04_interpretability.sh                             # importance, LOO, value effects, agreement
Q=<private folder> bash scripts/05_evaluation.sh                # bootstraps, calibration, curves, subtypes
```

Results go to `results/` (or `OUT=<folder>`). STraTS was trained on one NVIDIA H100 GPU;
the baselines and analyses run on a CPU. `docs/PIPELINE.md` describes each step.

Model selection uses the validation children only; test children are used only for the
reported results.

## Requirements

The results were produced with Python 3.10, PyTorch 2.1.2 (CUDA 12.1), scikit-learn 1.5.1,
XGBoost 1.5.2, Optuna 5.0.0, NumPy 1.23.5, pandas 1.5.3, SciPy 1.11.0 and Matplotlib 3.7.1
(`requirements.txt`). The data processing used pandas 1.5.3 and, for the laboratory steps,
PySpark 3.3.1 with Java 11. Its date parsing depends on the pandas version: pandas 2 rejects
or blanks dates written in a second format.

## Tests

```bash
python tests/make_fake_folds.py <new_data_dir>                           # made-up data
PY=python bash tests/run_pipeline.sh . <new_data_dir> <new_output_dir>   # every step on it, small settings
python tests/test_covariates.py                                          # and the other tests/test_*.py
```

## Names in the data

The outcome label is the column `adverse_outcome` (1 = the adverse outcome), and
`followup_end_day` is the day of the first outcome record (or of the last contact). The child
identifier column is `henkilotunnus`; it holds pseudonymised identifiers.

## Licence and credits

Code: Mine Öğretir (Computer Science Department, Aalto University, Espoo, Finland).
The code is released under the MIT licence (`LICENSE`). The code in `strats/` is adapted
from the STraTS code of Tipirneni and Reddy (<https://github.com/sindhura97/STraTS>, MIT
licence; see `THIRD_PARTY_NOTICES.md`):

> Tipirneni S, Reddy CK. Self-supervised transformer for sparse and irregularly sampled
> multivariate clinical time-series. ACM Transactions on Knowledge Discovery from Data.
> 2022;16(6):1–17.

If you use this code, please cite the article (reference added on publication) and this archived
version: Öğretir M. Code for "Predicting long-term adverse outcomes in neonates at risk", version 1.0.0.
Zenodo; 2026. <https://doi.org/10.5281/zenodo.24305229>
