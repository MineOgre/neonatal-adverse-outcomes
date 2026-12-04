#!/bin/bash
# Static features of the baseline models (baselines/make_features.py): one summary per variable,
# the time-fixed covariates only, and two time windows (days 0-30 and the rest).
#
#   D=<data folder> bash scripts/01_features.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
export NEO_DATASET_DIR=$(dirname "$D")   # make_features.py reads <NEO_DATASET_DIR>/processed
python baselines/make_features.py $F
python baselines/make_features.py $FC --covariates-only
python baselines/make_features.py $FT --two-window
say "features in $F, $FC, $FT"
