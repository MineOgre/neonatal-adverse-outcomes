#!/bin/bash
# Test results; nothing is trained, the saved test predictions are re-scored. STraTS: the run with
# median validation AP in each fold.
#   main/       paired bootstrap (5,000 replicates; one resample of the test children per fold, the
#               same for every model) of LR, RF, XGBoost, STraTS and STraTS with pretraining; pooled
#               estimates, calibration and decision curves after Platt recalibration
#   covariates/ the same for LR, RF and XGBoost on the time-fixed covariates only
#   ladder/     the same for the ablation ladder (rungs 0-5; rungs 2 and 3 with their own search)
#   curves/     mean precision-recall and ROC curves over the test folds
#   flag_overlap/  do LR and STraTS flag the same children
#   subtypes/   each outcome subtype alone and left out, and the subgroups by route into the cohort;
#               needs Q=<folder with first_outcome_subtype.csv and subgroups.csv>, written by
#               analysis/cohort_description.py --private-dir (child-level: keep it on the secure platform)
#   subtypes_any/  the same with each child in every subtype recorded by age seven (S8 Table), and
#   sensory/    the children whose outcome rests only on H53.0-H53.4 or H90.0-H90.2 left out (S9 Table);
#               both read the raw diagnoses: DIAG=<child_diagnoses_other_id.parquet> (default
#               ../MyData/child_diagnoses_other_id.parquet) and CHILD_INFO=<child_info.csv of data_processing>
# CPU only.
#
#   D=<data folder> Q=<private folder> bash scripts/05_evaluation.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
NB=${NB:-5000}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p $E
NAME=$(selected plain); PRE=$(selected pretrained)
ST=$(pick $S/optuna_plain/strats/$NAME)
SP=$(pick $S/optuna_pretrained/strats/$PRE)
T2=$(pick $S/optuna_plain_summaries_filled/strats/$(selected plain_summaries_filled))
T3=$(pick $S/optuna_plain_records_absent_time0/strats/$(selected plain_records_absent_time0))
for x in "STraTS:$ST" "STraTS pretrained:$SP" "rung 2:$T2" "rung 3:$T3"; do
  [ $(echo "${x#*:}" | tr ',' '\n' | grep -c .) -eq 5 ] || { say "${x%%:*}: expected 5 runs"; exit 1; }
done
main_models=(--model "Logistic regression=$B/retrain/*LogisticRegression*_predictions.csv"
  --model "Random Forest=$B/retrain/*RandomForest*_predictions.csv"
  --model "XGBoost=$B/retrain/*XGBoost*_predictions.csv"
  --model "STraTS=$ST" --model "STraTS pretrained=$SP")
# the same models as named in the curves and subtype tables
named_models=("${main_models[@]:0:8}" --model "STraTS, pretrained=$SP")
ladder_models=(--model "0 LR, covariates=$LB/cov/retrain/*LogisticRegression*_predictions.csv"
  --model "0 RF, covariates=$LB/cov/retrain/*RandomForest*_predictions.csv"
  --model "1 LR, one summary=$B/retrain/*LogisticRegression*_predictions.csv"
  --model "1 RF, one summary=$B/retrain/*RandomForest*_predictions.csv"
  --model "1b LR, two windows=$LB/tw/retrain/*LogisticRegression*_predictions.csv"
  --model "1b RF, two windows=$LB/tw/retrain/*RandomForest*_predictions.csv"
  --model "2 STraTS, LR input at time 0=$T2" --model "3 STraTS, records at time 0=$T3"
  --model "4 STraTS=$ST" --model "5 STraTS pretrained=$SP")
covariate_models=(--model "Logistic regression=$LB/cov/retrain/*LogisticRegression*_predictions.csv"
  --model "Random Forest=$LB/cov/retrain/*RandomForest*_predictions.csv"
  --model "XGBoost=$LB/cov/retrain/*XGBoost*_predictions.csv")

say "== main comparison"
python analysis/calibration_dca.py $E/main --recalibrate platt --n_bootstrap $NB "${main_models[@]}"
say "== time-fixed covariates only"
python analysis/calibration_dca.py $E/covariates --recalibrate platt --n_bootstrap $NB "${covariate_models[@]}"
say "== ablation ladder"
python analysis/calibration_dca.py $E/ladder --recalibrate platt --n_bootstrap $NB "${ladder_models[@]}"
say "== curves and flag overlap"
python analysis/pr_roc_curves.py $E/curves "${named_models[@]}"
python analysis/flag_overlap.py $E/flag_overlap --model "Logistic regression=$B/retrain/*LogisticRegression*_predictions.csv" \
  --model "STraTS=$ST"
if [ -n "${Q:-}" ]; then
  say "== outcome subtypes and subgroups"
  python analysis/outcome_subtype_sensitivity.py $E/subtypes --n_bootstrap $NB \
    --subtypes $Q/first_outcome_subtype.csv --subgroups $Q/subgroups.csv \
    --group "visual+hearing=visual,hearing" "${named_models[@]}"
  DIAG=${DIAG:-../MyData/child_diagnoses_other_id.parquet}
  CHILD_INFO=${CHILD_INFO:-saved_processed_data/child_info.csv}
  say "== every outcome subtype recorded by age seven (S8 Table)"
  python analysis/outcome_subtypes_by_age7.py $D/offlabel_90_days.h5 $DIAG $CHILD_INFO $Q/subtypes_by_age7.csv \
    $E/subtypes_any_counts
  python analysis/outcome_subtype_sensitivity.py $E/subtypes_any --n_bootstrap $NB --membership any \
    --subtypes $Q/subtypes_by_age7.csv --subgroups $Q/subgroups.csv --group "visual+hearing=visual,hearing" \
    "${named_models[@]}"
  say "== visual and hearing codes (S9 Table)"
  python analysis/sensory_codes.py $D/offlabel_90_days.h5 $DIAG $CHILD_INFO $Q/sensory_mild_only.csv $E/sensory_counts
  python analysis/outcome_subtype_sensitivity.py $E/sensory --n_bootstrap $NB --subtypes $Q/sensory_mild_only.csv \
    "${named_models[@]}"
else
  say "no Q: outcome subtypes skipped"
fi
say "== evaluation finished: $E"
