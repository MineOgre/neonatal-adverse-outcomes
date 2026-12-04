#!/bin/bash
# Run the data-processing steps in order, writing into a fresh output directory.
#
#   bash data_processing/run_all.sh <output_dir> [--with-lab]
#
# Run from the project directory. Existing files in saved_processed_data/ and
# prep_dataset/ are never written to. The laboratory steps need Spark and take
# long; without --with-lab the existing lab triplets are copied instead.
#
# The date parsing in these scripts depends on the pandas version: use the pandas
# version the dataset was built with (1.5.3). pandas 2 rejects, or with
# errors="coerce" silently blanks, dates written in a second format.
set -euo pipefail

OUT="${1:?usage: run_all.sh <output_dir> [--with-lab]}"
WITH_LAB="${2:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"

case "$(basename "$OUT")" in
  saved_processed_data|prep_dataset) echo "Refusing to write into $OUT: choose a new directory."; exit 1;;
esac
if [ -e "$OUT" ]; then echo "$OUT already exists: choose a new directory."; exit 1; fi

export NEO_PROCESSED_DIR="$OUT/saved_processed_data"
export NEO_DATASET_DIR="$OUT/prep_dataset"
mkdir -p "$NEO_PROCESSED_DIR/triplets" "$NEO_DATASET_DIR" "$OUT/logs"

# The laboratory steps can use another Python (one with pyspark): set NEO_SPARK_PYTHON to it
PYTHON=python
step() {
  echo "[$(date +%H:%M:%S)] $1"
  "$PYTHON" "$HERE/$1.py" > "$OUT/logs/$1.log" 2>&1 || {
    code=$?
    echo "FAILED: $1, exit code $code (see $OUT/logs/$1.log)"
    if [ "$code" -ge 128 ]; then echo "The process was stopped by the system (exit code 137 = out of memory)."; fi
    tail -5 "$OUT/logs/$1.log"; exit 1; }
}

python -c "import pandas; print('pandas', pandas.__version__)"

step child_info
step child_info_to_triplets
step outcome_records
step diagnoses_to_triplets
step combine_child_medication
step child_medication
step child_medication_to_triplets
step maternal_medication
step maternal_medication_to_triplets
step growth
step growth_to_triplets
step hospital_days

if [ "$WITH_LAB" = "--with-lab" ]; then
  PYTHON="${NEO_SPARK_PYTHON:-python}"
  step lab_results
  step lab_to_triplets
  PYTHON=python
else
  echo "[$(date +%H:%M:%S)] lab steps skipped: copying existing lab triplets"
  cp -R saved_processed_data/triplets/output_triplets "$NEO_PROCESSED_DIR/triplets/"
fi

step combine_triplets

step cohort_selection
step make_split
step make_folds

echo "[$(date +%H:%M:%S)] done. Outputs in $OUT"
