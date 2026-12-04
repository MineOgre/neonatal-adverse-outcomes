#!/bin/bash
# What the models use, for STraTS without pretraining (the run with median validation AP in each
# fold) and logistic regression (each fold's model):
#   - perturbation importance (analysis/ablation.py; LR: baselines/importance.py), summarised over
#     the folds (analysis/global_effects.py, decrease in average precision), and its shortlist
#   - leave-one-out (LOO) attribution (analysis/loo_attribution.py), loo_report.py
#   - value effects of the shortlisted variables (analysis/value_effects.py, value_effects_report.py)
#   - agreement between the two models (model_agreement.py), and of the importance rankings
#     between the splits, models and methods (ranking_agreement.py)
#   - STraTS head decomposition (time-dependent part vs covariates) with its paired bootstrap,
#     and the embeddings of fold 1 (embeddings.py, embedding_plot.py)
# Needs scripts/02_strats.sh plain and scripts/03_baselines.sh. The STraTS analyses use the GPU.
# Each analysis refuses an existing output folder: set aside a step cut off by a stop.
#
#   D=<data folder> bash scripts/04_interpretability.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
NB=${NB:-5000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p $I/logs
NAME=$(selected plain)
RUNS=$(python analysis/select_runs.py --metric ap $S/optuna_plain/strats/$NAME/fold_?_run_?)
[ $(echo $RUNS | wc -w) -eq 5 ] || { say "expected 5 runs, got: $RUNS"; exit 1; }
b(){ basename $1; }
JOBS=()
wait_jobs(){ local ok=0; for j in "${JOBS[@]}"; do wait $j || ok=1; done; JOBS=(); return $ok; }

say "== STraTS per run: ablation | LOO -> head decomposition -> embeddings"
for r in $RUNS; do
  python analysis/ablation.py $r $D $I/ablation/$(b $r) > $I/logs/ablation_$(b $r).txt 2>&1 & JOBS+=($!)
  ( for a in loo_attribution head_decomposition embeddings; do
      python analysis/$a.py $r $D $I/$a/$(b $r) > $I/logs/${a}_$(b $r).txt 2>&1
    done ) & JOBS+=($!)
done
wait_jobs || { say "a STraTS analysis FAILED (see $I/logs)"; exit 1; }

say "== global effects and shortlist; value effects; logistic regression"
python analysis/global_effects.py $I/global_effects $I/ablation/* --metric average_precision --names $L
V=$(cat $I/global_effects/shortlist_test.txt)
for r in $RUNS; do
  python analysis/value_effects.py $r $D $I/value_effects/$(b $r) --variables "$V" > $I/logs/value_$(b $r).txt 2>&1 & JOBS+=($!)
done
( export OMP_NUM_THREADS=8
  python baselines/importance.py $B/retrain $F $I/lr_importance --model lr --variables "$V" > $I/logs/lr_importance.txt 2>&1 ) & JOBS+=($!)
wait_jobs || { say "value effects or LR importance FAILED (see $I/logs)"; exit 1; }

say "== reports"
python analysis/loo_report.py $I/loo_report $I/loo_attribution/* --names $L
python analysis/value_effects_report.py $I/value_effects_report $I/value_effects/* --names $L
P=$I/lr_importance
python analysis/global_effects.py $I/lr_global_effects $P/fold_* --metric average_precision --names $L
python analysis/loo_report.py $I/lr_loo_report $P/fold_* --names $L
python analysis/value_effects_report.py $I/lr_value_effects_report $P/fold_* --names $L
python analysis/model_agreement.py $I/model_agreement \
  --a "Logistic regression" $I/lr_global_effects $I/lr_loo_report --b STraTS $I/global_effects $I/loo_report \
  --value-effects-a $I/lr_value_effects_report/value_effects_summary.csv \
  --value-effects-b $I/value_effects_report/value_effects_summary.csv --top-only 20
F1=$(for r in $RUNS; do b $r; done | grep fold_1_)
python analysis/embedding_plot.py $I/embedding_plot_f1 $I/embeddings/$F1

say "== head decomposition: paired bootstrap"
H=$I/head_decomposition
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python analysis/calibration_dca.py $I/boot_decomp_platt --recalibrate platt \
  --n_bootstrap $NB --model "Full=$H/*/predictions_full.csv" \
  --model "Time-dependent only=$H/*/predictions_time_only.csv" --model "Covariates only=$H/*/predictions_demo_only.csv"
say "== logistic regression coefficients; Figs 3-5"
python analysis/lr_coefficients.py $B/retrain $I/lr_coefficients
python analysis/ranking_agreement.py $I/ranking_agreement --strats-ablation $I/ablation/* --lr-ablation $P/fold_* \
  --strats-loo $I/loo_attribution/* --lr-loo $P/fold_* --lr-coefficients $I/lr_coefficients/lr_coefficients_variables.csv
python figures/make_fig3.py $I $I/figures
python figures/make_fig4_fig5.py $I $I/figures
say "== interpretability finished: $I"
