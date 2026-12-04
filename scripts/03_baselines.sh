#!/bin/bash
# Logistic regression, random forest and XGBoost (baselines/optuna_tune.py, baselines/retrain.py):
# Optuna search with 40 trials on folds 1-3 (validation average precision), the 3 best settings
# confirmed on folds 4-5, then the selected setting on every fold (random forest and XGBoost:
# 3 seeds, the run with median validation AP kept; logistic regression: once).
#   $B           LR, RF, XGBoost on the one-summary features (main comparison, ladder rung 1)
#   $LB/cov      LR, RF and XGBoost on the covariates only (ladder rung 0; the covariates-only rows of
#                the model comparison)
#   $LB/tw       LR and RF on two time windows (ladder rung 1b)
# CPU only. A search resumes from its journal after a stop. For a test only: TRIALS=<n> (default 40).
#
#   D=<data folder> bash scripts/03_baselines.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
TRIALS=${TRIALS:-40}
JOBS=${JOBS:-$(nproc --all 2>/dev/null || getconf _NPROCESSORS_ONLN)}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
tune(){ local feats=$1 out=$2; shift 2
  for m in "$@"; do
    say "== $out: $m"
    python baselines/optuna_tune.py $m $feats $out --trials $TRIALS --jobs $JOBS
  done
  [ -f $out/retrain/index.json ] || python baselines/retrain.py $out $feats $out/retrain --select ap; }
tune $F $B lr rf xgb
tune $FC $LB/cov lr rf xgb
tune $FT $LB/tw lr rf
say "== baselines finished: $B/retrain, $LB/cov/retrain, $LB/tw/retrain"
