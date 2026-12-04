# STraTS

STraTS (Tipirneni and Reddy, "Self-supervised transformer for sparse and irregularly
sampled multivariate clinical time-series", ACM TKDD 2022), adapted from the authors' code
(<https://github.com/sindhura97/STraTS>, MIT licence; see `../THIRD_PARTY_NOTICES.md`).
Each child is a set of records (time, variable, value) plus the time-fixed covariates.

| File | Content |
|---|---|
| `train.py` | one training run: without pretraining, pretraining (`--pretrain 1`), or fine-tuning a pretrained model (`--load_ckpt_path`) |
| `data.py` | fold data: records, absence records, time-fixed covariates, scaling from the training children; the pretraining task |
| `covariates.py` | filling missing time-fixed covariates (shared with the baselines) |
| `model.py` | the model (parameter names as in the original code) |
| `evaluate.py` | AUROC, AUPRC (trapezoid rule), average precision, F2 and other metrics |
| `batching.py` | training and evaluation batches under an attention-memory budget |
| `optuna_search.py` | hyperparameter search, top-3 check, final runs, ablation ladder runs |
| `launch.py` | runs several trainings at a time for `optuna_search.py`: retries, GPU memory |

## Input

`--inputs records_absent`, the input of the reported STraTS models: the recorded values,
plus one **absence record** (value 0) for each diagnosis, medication, ward and qualitative
laboratory variable the child never had: at the median record time of that variable in the
training children (`--absent_time median`), for maternal medication at mid-gestation.
Qualitative laboratory variables are those whose training values are only -1/1 or a single
value. The baselines see the same information as a 0
in their summary columns. The ablation ladder uses `summaries_filled` (the baselines'
summaries as records at time 0, `--summary_dir`) and `records_absent_time0` (the same
records with every time set to 0).

## Training

Fixed settings (`launch.py` `FIXED`, `optuna_search.py` `RUN_FIXED`): AdamW; mini-batches
of up to 32 children, fewer when the batch would exceed the attention-memory budget
(`batching.py`); at most 100 epochs; early stopping after 10 epochs without improvement in
validation average precision (`--select_metric ap`), which also selects the checkpoint;
learning rate halved after 5 such epochs (minimum 1e-6); the loss weights children with the
adverse outcome by the ratio of training children without and with it; bf16 mixed
precision on the GPU; seed 1000 + run number. All records of each child are used
(`--max_obs -1`).

Pretraining: masked-value prediction on the training children of the fold, learning rate
5e-4, dropout 0.1, the same input; the fine-tuning starts from its checkpoint.

## Search (`optuna_search.py`)

Optuna TPE sampler, no pruning, 20 trials, each trained once on folds 1-3; a trial's value
is its mean validation average precision. Space: hidden size 16/32/64/128, 1-3 layers,
2/4/8 heads, dropout 0-0.3, learning rate 1e-4 to 3e-3 (log scale, `--lr-max 3e-3`),
weight decay 1e-4 to 1e-1 (log scale). The 3 best settings are also trained on folds 4-5,
and the one with the highest 5-fold mean validation average precision is selected
(`selected.json`). It is then trained on 5 folds x 3 runs; in each fold the run with the
median validation average precision is analysed (`analysis/select_runs.py --metric ap`).
With pretraining (`--arm pretrained`), each architecture is pretrained once per fold and
the trial tunes the fine-tuning. `scripts/02_strats.sh` gives the commands.
