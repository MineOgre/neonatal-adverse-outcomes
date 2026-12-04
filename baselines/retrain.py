"""Retrain the tuned baseline models on the training children and evaluate them.

For each model and fold: take the selected parameters from optuna_tune.py,
train on the training children (random forest and XGBoost: 3 seeds, the run
with the median validation score is kept; logistic regression: once, seed
42), choose the decision threshold that maximises F1 on the
validation children, and score the test children. Writes
<output_dir>/90_days_<fold>_<Model>_<imputation>.json and index.json, and
for each the children's validation and test probabilities
(..._predictions.csv; identifiers included, keep it with the data), and the
fitted model of the kept run (..._model.joblib, for baselines/importance.py).

    python baselines/retrain.py <experiments_dir> <imputed_dir> <output_dir> --select ap

<experiments_dir> holds the experiment_results_* folders written by
optuna_tune.py. Runs and imputations are chosen by validation average
precision with --select ap (used in this study), or by the trapezoid AUPRC.
"""
import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, average_precision_score, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

MODELS = ["Logistic Regression", "Random Forest", "XGBoost"]
RANDOM_MODELS = {"Random Forest", "XGBoost"}
N_RUNS = 3
SEED = 42


def pr_auc(metrics):
    return metrics.get("pr_auc", metrics.get("avg_precision"))


SELECT = "auprc"  # --select (ap = average precision, as the Optuna searches)


def score(metrics):
    """What models, runs and imputations are chosen by."""
    return pr_auc(metrics) if SELECT == "ap" else metrics["auprc"]


TUNING_FOLDERS = "experiment_results_V3,experiment_results_RF_V3,experiment_results_XGB_V3"
SKIP_DIRS = {"venv", ".venv", "__pycache__", ".git", "plots", "best_results"}


def read_experiments(folder, tuning_folders):
    """Tuning results (*experiment*.json) in the given subfolders of folder.

    Only these folders are read: other tuning rounds in folder (older
    experiment_results* folders) would otherwise compete for the best
    configuration. If none of them exists, the whole folder is searched.
    """
    roots = [os.path.join(folder, f) for f in tuning_folders.split(",") if f.strip()]
    roots = [r for r in roots if os.path.isdir(r)] or [folder]
    paths = []
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            paths += [os.path.join(dirpath, f) for f in filenames
                      if f.lower().endswith(".json") and "experiment" in f.lower()]
    experiments = []
    for path in sorted(paths):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            data = data[0]
        if data.get("model_type") is None:  # inferred from the file name
            if "best_cv_score" in data or str(data.get("model", "")).startswith("XGBClassifier"):
                data["model_type"] = "XGBoost"
            elif "Random Forest" in path or "experiment_results_RF" in path:
                data["model_type"] = "Random Forest"
            elif "experiment_results" in path:
                data["model_type"] = "Logistic Regression"
        if data.get("observation_age") and data.get("model_type") in MODELS:
            data["path"] = path
            experiments.append(data)
    return experiments


def choose_imputation(experiments, split):
    """Per model, the imputation with the higher score averaged over folds."""
    chosen = {}
    for model in MODELS:
        means = {}
        for method in ("mean", "median"):
            scores = [score(e[f"{split}_metrics"]) for e in experiments
                      if e["model_type"] == model and e["imputation_method"] == method]
            if scores:
                means[method] = np.mean(scores)
        if means:
            # Ties go to mean imputation
            chosen[model] = "mean" if means.get("mean", 0.0) >= means.get("median", 0.0) else "median"
    return chosen


def load(imputed_dir, fold, method):
    with pd.HDFStore(os.path.join(imputed_dir, f"imputed_data_{fold}_{method}.h5"), mode="r") as store:
        X = {part: store[f"X_{part}"] for part in ("train", "val", "test")}
        y = {part: store[f"y_{part}"].squeeze() for part in ("train", "val", "test")}
    ids = {part: x["henkilotunnus"].values for part, x in X.items()}
    X = {part: x.drop("henkilotunnus", axis=1) for part, x in X.items()}
    X = {part: x.astype("float32") for part, x in X.items()}
    if any(x.isna().any().any() for x in X.values()):
        raise ValueError("Missing values in the imputed data.")
    return X, y, ids


def build(model, params, seed):
    params = {k.split("__", 1)[1] if "__" in k else k: v for k, v in params.items()}
    if model == "Logistic Regression":
        return LogisticRegression(**params, random_state=SEED if seed is None else seed)
    if model == "Random Forest":
        return RandomForestClassifier(**{**params, "random_state": seed})
    params.setdefault("tree_method", "hist")
    params.setdefault("n_jobs", -1)
    return xgb.XGBClassifier(**{**params, "random_state": seed})


def best_f1_threshold(y, proba):
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    i = int(np.argmax(f1))
    return 0.5 if i >= len(thresholds) else float(thresholds[i])


def metrics(y, proba, threshold):
    predicted = (proba >= threshold).astype(int)
    precision, recall, _ = precision_recall_curve(y, proba)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "f2": float(fbeta_score(y, predicted, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "auprc": float(auc(recall, precision)),
    }


def curves(y, proba):
    precision, recall, pr_thresholds = precision_recall_curve(y, proba)
    fpr, tpr, roc_thresholds = roc_curve(y, proba)
    return ({"precision": precision, "recall": recall, "thresholds": pr_thresholds},
            {"fpr": fpr, "tpr": tpr, "thresholds": roc_thresholds})


def importance(model, estimator, columns):
    if model == "Logistic Regression":
        return {c: float(w) for c, w in zip(columns, estimator.coef_.ravel())}
    return {c: float(v) for c, v in zip(columns, estimator.feature_importances_)}


def direction(X_val, proba):
    """Sign of the correlation between each feature and the predicted probability."""
    corr = X_val.corrwith(pd.Series(proba, index=X_val.index))
    return {c: (0 if pd.isna(v) or v == 0 else int(np.sign(v))) for c, v in corr.items()}


def to_json(obj):
    if isinstance(obj, np.ndarray):
        return np.where(np.isfinite(obj), obj, None).tolist()
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json(v) for v in obj]
    return obj


def run(model, params, seed, X, y):
    estimator = build(model, params, seed)
    estimator.fit(X["train"], y["train"])
    proba = {part: estimator.predict_proba(X[part])[:, 1] for part in ("val", "test")}
    threshold = best_f1_threshold(y["val"], proba["val"])
    val_pr, val_roc = curves(y["val"], proba["val"])
    test_pr, test_roc = curves(y["test"], proba["test"])
    return {
        "random_state": seed,
        "val_metrics": metrics(y["val"], proba["val"], threshold),
        "test_metrics": metrics(y["test"], proba["test"], threshold),
        "threshold": threshold,
        "feature_importance": importance(model, estimator, list(X["train"].columns)),
        "direction_signals": direction(X["val"], proba["val"]),
        "curves": {"val_pr": val_pr, "val_roc": val_roc, "test_pr": test_pr, "test_roc": test_roc},
        "proba": proba,
        "estimator": estimator,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments_dir")
    parser.add_argument("imputed_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--tuning_folders", default=TUNING_FOLDERS,
                        help="comma-separated subfolders of experiments_dir with the tuning results to use")
    parser.add_argument("--select", default="auprc", choices=["auprc", "ap"],
                        help="validation metric for runs and imputation: auprc = trapezoid area (default), "
                             "ap = average precision (with baselines/optuna_tune.py)")
    parser.add_argument("--models", default=",".join(MODELS),
                        help="comma-separated models to retrain (default: all three)")
    args = parser.parse_args()
    models = args.models.split(",")
    assert all(m in MODELS for m in models), f"--models: choose from {MODELS}"
    global SELECT
    SELECT = args.select
    os.makedirs(args.output_dir, exist_ok=True)

    experiments = read_experiments(args.experiments_dir, args.tuning_folders)
    chosen = choose_imputation(experiments, "val")
    print(f"Imputation per model: {chosen}")

    # One tuned configuration per fold and model (the best on validation if there are several)
    configs = {}
    for e in experiments:
        if e["model_type"] not in models or chosen.get(e["model_type"]) != e["imputation_method"]:
            continue
        key = (e["observation_age"], e["model_type"])
        if key not in configs or score(e["val_metrics"]) > score(configs[key]["val_metrics"]):
            configs[key] = e

    outputs = []
    for (fold, model), e in configs.items():
        method = e["imputation_method"]
        X, y, ids = load(args.imputed_dir, fold, method)
        n_runs = N_RUNS if model in RANDOM_MODELS else 1
        seeds = [SEED + i for i in range(n_runs)] if n_runs > 1 else [None]
        runs = [run(model, e["best_params"], seed, X, y) for seed in seeds]
        for i, r in enumerate(runs):
            r["run_idx"] = i
        selected = runs[int(np.argsort([score(r["val_metrics"]) for r in runs])[len(runs) // 2])]

        result = {
            "fold": fold,
            "observation_age": fold,
            "imputation_method": method,
            "model_type": model,
            "best_params": e["best_params"],
            "source_experiment_json": e["path"],
            "dominating_imputation": True,
            "trained_on_full_training_set": True,
            "val_metrics": selected["val_metrics"],
            "test_metrics": selected["test_metrics"],
            "threshold": selected["threshold"],
            "feature_importance": selected["feature_importance"],
            "direction_signals": selected["direction_signals"],
            "curves": selected["curves"],
            "n_runs": n_runs,
            "selected_run_idx": selected["run_idx"] if n_runs > 1 else None,
            "all_runs_val_pr_auc": [r["val_metrics"]["pr_auc"] for r in runs] if n_runs > 1 else None,
            "data_info": {"n_train": len(X["train"]), "n_val": len(X["val"]), "n_test": len(X["test"]),
                          "n_features": X["train"].shape[1]},
        }
        path = os.path.join(args.output_dir, f"{fold}_{model.replace(' ', '')}_{method}.json")
        with open(path, "w") as f:
            json.dump(to_json(result), f, indent=2)
        # Each child's predicted probability (validation and test) of the selected run;
        # holds identifiers, so it stays where the data are
        pd.concat([pd.DataFrame({"henkilotunnus": ids[part], "fold": int(str(fold).rsplit("_", 1)[-1]),
                                 "split": part, "label": np.asarray(y[part]).astype(int),
                                 "probability": selected["proba"][part]}) for part in ("val", "test")]) \
            .to_csv(path.replace(".json", "_predictions.csv"), index=False)
        joblib.dump(selected["estimator"], path.replace(".json", "_model.joblib"))
        outputs.append({"fold": fold, "model": model, "imputation_method": method, "output": path,
                        "val_pr_auc": result["val_metrics"]["pr_auc"], "test_pr_auc": result["test_metrics"]["pr_auc"],
                        "val_roc_auc": result["val_metrics"]["roc_auc"],
                        "test_roc_auc": result["test_metrics"]["roc_auc"],
                        "val_auprc": result["val_metrics"]["auprc"],
                        "test_auprc": result["test_metrics"]["auprc"]})
        print(f"{model} {fold} ({method}): test PR-AUC {result['test_metrics']['pr_auc']:.4f}, "
              f"ROC-AUC {result['test_metrics']['roc_auc']:.4f}")

    with open(os.path.join(args.output_dir, "index.json"), "w") as f:
        json.dump({"dominating_imputation_per_model": chosen, "results": outputs,
                   "total_models_retrained": len(outputs), "total_models_found": len(configs)}, f, indent=2)
    summary = pd.DataFrame(outputs).pivot_table(values="test_pr_auc", index="model", columns="fold")
    print(f"\nTest PR-AUC:\n{summary.to_string()}\nMean over folds:\n{summary.mean(axis=1).to_string()}")


if __name__ == "__main__":
    main()
