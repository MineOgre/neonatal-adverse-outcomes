#!/usr/bin/env bash
# Run the training, baseline and analysis code on made-up data (tests/make_fake_folds.py),
# with small settings on the CPU, along the steps that produced the reported results.
#
#     PY=python bash tests/run_pipeline.sh <code_dir> <data_dir> <new_output_dir>
#
# Output paths are relative to <new_output_dir>. TRAIN_EXTRA: more strats/train.py options
# for every training. Not covered: data_processing (needs the raw register extracts).
set -euo pipefail
CODE=$(cd "$1" && pwd)
DATA=$(cd "$2" && pwd)
mkdir "$3"
cd "$3"
PY=${PY:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE PYTHONHASHSEED=0
FOLD_DATA="$DATA/processed"
read -r -a EXTRA <<< "${TRAIN_EXTRA:-}"
SMALL=(--data_dir "$FOLD_DATA" --fold 1 --run 1 --seed 1000 --hid_dim 8 --num_layers 2 --num_heads 2
       --dropout 0.1 --attention_dropout 0.1 --lr 5e-4 --train_batch_size 8 --eval_batch_size 8
       --max_epochs 3 --patience 15 --lr_scheduler plateau --print_train_loss_every 10
       ${EXTRA[@]+"${EXTRA[@]}"})
INPUT=(--inputs records_absent --absent_time median --select_metric ap)  # STraTS input of the study
SEARCH_EXTRA="--max_epochs 2 --print_train_loss_every 10 ${TRAIN_EXTRA:-}"

mkdir console
n=0
step() {  # run a command, its console output to console/<number>.out
    n=$((n + 1))
    echo ">> [$n] $*"
    "$@" > "console/$n.out" 2>&1 || { echo "FAILED (see console/$n.out): $*"; tail -20 "console/$n.out"; exit 1; }
}
S="$CODE/strats"; A="$CODE/analysis"; B="$CODE/baselines"

# Baseline features: one summary per variable, covariates only, two windows
NEO_DATASET_DIR="$DATA" step "$PY" "$B/make_features.py" features
NEO_DATASET_DIR="$DATA" step "$PY" "$B/make_features.py" features_cov --covariates-only
NEO_DATASET_DIR="$DATA" step "$PY" "$B/make_features.py" features_tw --two-window

# STraTS on one fold: without pretraining (the compared model), pretraining + fine-tuning,
# and the ablation ladder's inputs (baseline summaries at time 0, records at time 0)
step "$PY" "$S/train.py" "${SMALL[@]}" "${INPUT[@]}" --output_dir strats_np
step "$PY" "$S/train.py" "${SMALL[@]}" "${INPUT[@]}" --pretrain 1 --output_dir strats_pt
step "$PY" "$S/train.py" "${SMALL[@]}" "${INPUT[@]}" --output_dir strats_pt \
    --load_ckpt_path strats_pt/checkpoint_best.bin
step "$PY" "$S/train.py" "${SMALL[@]}" --inputs summaries_filled --summary_dir features --select_metric ap \
    --output_dir ladder_summaries
step "$PY" "$S/train.py" "${SMALL[@]}" --inputs records_absent_time0 --absent_time median --select_metric ap \
    --output_dir ladder_time0

# Analyses of the STraTS run without pretraining
run=strats_np
step "$PY" "$A/ablation.py" "$run" "$FOLD_DATA" ablation --repeats 2
step "$PY" "$A/value_effects.py" "$run" "$FOLD_DATA" value_effects \
    --variables "cB-pH_lab,N03AA02_childmed,Q90_diagnosis,birth_weight_demog,gender_code_demog"
step "$PY" "$A/loo_attribution.py" "$run" "$FOLD_DATA" loo --n_samples 20
step "$PY" "$A/head_decomposition.py" "$run" "$FOLD_DATA" decomposition
step "$PY" "$A/embeddings.py" "$run" "$FOLD_DATA" embeddings

# Baselines: Optuna search (folds 1-3, top 2 confirmed on folds 4-5), retraining on all five folds
for model in lr rf xgb; do
    step "$PY" "$B/optuna_tune.py" "$model" features tuning --trials 3 --top 2 --jobs 2
done
step "$PY" "$B/retrain.py" tuning features retrain --select ap
step "$PY" "$B/importance.py" retrain features lr_importance --model lr --folds 1 --repeats 2 \
    --variables "cB-pH_lab,N03AA02_childmed,Q90_diagnosis"

# Paired bootstrap, calibration and decision curves (fold 1)
step "$PY" "$A/calibration_dca.py" calibration --n_bootstrap 50 \
    --model "STraTS=$run/predictions.csv" \
    --model "Random Forest=retrain/90_days_1_RandomForest_*_predictions.csv" \
    --model "Logistic regression=retrain/90_days_1_LogisticRegression_*_predictions.csv"

# STraTS search as run for the study (small): Optuna search on folds 1-3, top-2 check on
# folds 4-5, final runs; the run with median validation AP per fold
step "$PY" "$S/optuna_search.py" search "$FOLD_DATA" search --arm plain --trials 2 --parallel-trials 1 \
    --extra "$SEARCH_EXTRA"
step "$PY" "$S/optuna_search.py" confirm "$FOLD_DATA" search --arm plain --top 2 --parallel 2 --extra "$SEARCH_EXTRA"
step "$PY" "$S/optuna_search.py" final "$FOLD_DATA" search --arm plain --runs 1 2 --parallel 2 --extra "$SEARCH_EXTRA"
NAME=$("$PY" -c "import json; print(json.load(open('search/optuna_plain/selected.json'))['name'])")
"$PY" "$A/select_runs.py" --metric ap search/optuna_plain/strats/$NAME/fold_?_run_? > selected_runs.txt 2> /dev/null
echo "done: $(pwd)"
