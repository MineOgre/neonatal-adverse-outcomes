"""Coefficients of the selected logistic regression in each fold, per input and per variable.

    python analysis/lr_coefficients.py <retrain_dir> <new_output_dir>

<retrain_dir>: the baselines retrain output (e.g. results/baselines/retrain) with
90_days_<fold>_LogisticRegression_<imputation>.json, one file per fold; the coefficients are the
"feature_importance" of each file (baselines/retrain.py). If a fold has files for more than one
imputation, the one in index.json ("dominating_imputation_per_model") is used.

Writes (model coefficients only, no data on children):
  lr_coefficients_inputs.csv     one row per input: coefficient in each fold, folds with a
                                 non-zero coefficient, mean coefficient
  lr_coefficients_variables.csv  one row per variable (an input and its "_not_recorded"
                                 indicator form one variable, as in the importance analyses):
                                 folds in which any of its inputs is non-zero
"""
import argparse
import glob
import json
import os
import re
import sys

import pandas as pd

MODEL = "LogisticRegression"


def variable_of(column):
    return column.replace("_not_recorded", "")


def chosen_files(retrain_dir):
    files = sorted(glob.glob(os.path.join(retrain_dir, f"90_days_*_{MODEL}_*.json")))
    by_fold = {}
    for f in files:
        m = re.fullmatch(rf"90_days_(\d+)_{MODEL}_(.+)\.json", os.path.basename(f))
        if m:
            by_fold.setdefault(int(m.group(1)), {})[m.group(2)] = f
    if not by_fold:
        sys.exit(f"no 90_days_<fold>_{MODEL}_<imputation>.json in {retrain_dir}")
    chosen = None
    if any(len(v) > 1 for v in by_fold.values()):
        index = os.path.join(retrain_dir, "index.json")
        if not os.path.exists(index):
            sys.exit("more than one imputation per fold and no index.json to choose from")
        dom = json.load(open(index))["dominating_imputation_per_model"]
        chosen = dom.get("Logistic Regression", dom.get(MODEL))
        if chosen is None:
            sys.exit(f"index.json has no imputation for logistic regression: {dom}")
    out = {}
    for fold, files_ in sorted(by_fold.items()):
        imp = chosen if chosen is not None else next(iter(files_))
        if imp not in files_:
            sys.exit(f"fold {fold}: no file for imputation {imp}")
        out[fold] = files_[imp]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("retrain_dir")
    ap.add_argument("output_dir")
    a = ap.parse_args()
    if os.path.exists(a.output_dir):
        sys.exit(f"{a.output_dir} already exists; give a new folder name.")
    files = chosen_files(a.retrain_dir)
    coefs = {}
    for fold, f in files.items():
        r = json.load(open(f))
        coefs[f"coef_fold{fold}"] = pd.Series(r["feature_importance"], dtype=float)
        print(f"fold {fold}: {os.path.basename(f)} {r.get('best_params', '')}")
    inputs = pd.DataFrame(coefs)
    if inputs.isna().any().any():
        sys.exit("the folds have different input columns")
    fold_cols = list(coefs)
    inputs["folds_nonzero"] = (inputs[fold_cols] != 0).sum(axis=1)
    inputs["mean_coef"] = inputs[fold_cols].mean(axis=1)
    inputs.index.name = "input"
    inputs.insert(0, "variable", [variable_of(c) for c in inputs.index])

    nz = (inputs[fold_cols] != 0).groupby(inputs["variable"]).any()
    variables = pd.DataFrame({"n_inputs": inputs.groupby("variable").size(),
                              "folds_nonzero": nz.sum(axis=1)})
    os.makedirs(a.output_dir)
    inputs.to_csv(os.path.join(a.output_dir, "lr_coefficients_inputs.csv"))
    variables.to_csv(os.path.join(a.output_dir, "lr_coefficients_variables.csv"))
    print(f"{len(inputs)} inputs, {len(variables)} variables")
    print("non-zero inputs per fold:", {c: int((inputs[c] != 0).sum()) for c in fold_cols})
    print("variables non-zero in at least one fold:", int((variables["folds_nonzero"] > 0).sum()),
          "| in all folds:", int((variables["folds_nonzero"] == len(fold_cols)).sum()))
    print(f"written to {a.output_dir}")


if __name__ == "__main__":
    main()
