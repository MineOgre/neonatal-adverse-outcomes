#!/bin/bash
# STraTS (strats/optuna_search.py), one arm: plain (without pretraining) or pretrained.
#   search   Optuna TPE, 20 trials on folds 1-3, value = mean validation average precision;
#            learning rates 1e-4 to 3e-3; 2 trials at a time, at most 6 trainings at once
#   confirm  the 3 best settings also on folds 4-5; the best 5-fold mean validation AP is selected
#   final    the selected setting on 5 folds x 3 runs
#   ladder   (plain arm only) ablation ladder rungs 2 and 3 (the baselines' summaries at time 0, and
#            the records at time 0), each with its own search, confirm and final runs as above
#            (--rung; into optuna_plain_<input>)
# Every step resumes after a stop (finished trainings are reused). A GPU is needed in practice.
# For a test only: TRIALS=<n> (default 20), EXTRA="<more train.py options>", e.g. "--max_epochs 2".
#
#   D=<data folder> bash scripts/02_strats.sh plain
#   D=<data folder> bash scripts/02_strats.sh pretrained
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
ARM=${1:?usage: 02_strats.sh plain|pretrained}
LR_MAX=3e-3
TRIALS=${TRIALS:-20}
EXTRA=${EXTRA:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${OMP_NUM_THREADS:-2}
say "== $ARM: search"
python strats/optuna_search.py search $D $S --arm $ARM --trials $TRIALS --parallel-trials 2 --max-trainings 6 --lr-max $LR_MAX \
  --extra "$EXTRA"
python strats/optuna_search.py summary $S --arm $ARM --lr-max $LR_MAX | tail -3
say "== $ARM: top 3 on all folds"
python strats/optuna_search.py confirm $D $S --arm $ARM --parallel 6 --lr-max $LR_MAX --extra "$EXTRA"
say "selected: $(selected $ARM)"
say "== $ARM: final runs, 5 folds x 3 runs"
python strats/optuna_search.py final $D $S --arm $ARM --parallel 6 --lr-max $LR_MAX --extra "$EXTRA"
if [ "$ARM" = plain ]; then
  [ -d $F ] || { say "no $F: run scripts/01_features.sh first (the ladder's rung 2 uses it)"; exit 1; }
  for r in summaries_filled records_absent_time0; do
    o=(--arm plain --rung $r --summary-dir $F --lr-max $LR_MAX --extra "$EXTRA")
    say "== ladder, $r: own search"
    python strats/optuna_search.py search $D $S "${o[@]}" --trials $TRIALS --parallel-trials 2 --max-trainings 6
    python strats/optuna_search.py summary $S --arm plain --rung $r --lr-max $LR_MAX | tail -2
    python strats/optuna_search.py confirm $D $S "${o[@]}" --parallel 6
    python strats/optuna_search.py final $D $S "${o[@]}" --parallel 6
  done
fi
say "== $ARM finished: $S/optuna_$ARM"
