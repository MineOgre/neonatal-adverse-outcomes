# Settings shared by the scripts in this folder (sourced, not run).
#   D    the STraTS data folder: offlabel_90_days_<fold>.h5 etc. from data_processing/run_all.sh
#        (<output_dir>/prep_dataset/processed)
#   OUT  where all results go (default: results)
D=${D:?set D to the data folder written by data_processing (prep_dataset/processed)}
OUT=${OUT:-results}
F=$OUT/features            # baselines' features: one summary per variable (ladder rung 1, main comparison)
FC=$OUT/features_cov       # time-fixed covariates only (ladder rung 0)
FT=$OUT/features_tw        # two time windows (ladder rung 1b)
S=$OUT/strats              # STraTS: optuna_plain/ (without pretraining) and optuna_pretrained/
B=$OUT/baselines           # LR, RF, XGBoost on $F
LB=$OUT/baselines_ladder   # LR and RF on $FC (cov/) and $FT (tw/)
I=$OUT/interpretability
E=$OUT/evaluation
L=analysis/variable_labels.csv
mkdir -p $OUT
say(){ echo "$(date '+%F %H:%M:%S') $*"; }
# the selected STraTS setting of an arm, and the run with median validation AP per fold of a folder
selected(){ python -c "import json; print(json.load(open('$S/optuna_$1/selected.json'))['name'])"; }
pick(){ python analysis/select_runs.py --metric ap $1/fold_?_run_? 2>/dev/null | sed 's|$|/predictions.csv|' | paste -sd, - ; }
