"""Bayesian hyperparameter search of a baseline model with Optuna, as for STraTS
(strats/optuna_search.py): TPE sampler (seed SEED), no pruning, --trials trials;
one trial = one setting (the imputation, mean or median, is one of its choices)
fitted on the training children of each of --folds and scored by average
precision on their validation children; the trial's value is the mean over the
folds. The test children are not used.
A study with more finished trials than --trials runs no trial: confirmation and trials.csv use
its first --trials finished trials only.
Confirmation (as strats/optuna_search.py confirm): the --top 3 distinct settings
of the search are also fitted on the other folds (4-5), and the one with the
highest mean validation AP over all 5 folds is selected (confirm.json; the same
command reuses finished confirmations). --top 1 gives the search's best.

    python baselines/optuna_tune.py {lr,rf,xgb} <imputed_dir> <output_dir>
        [--trials 40] [--folds 1 2 3] [--top 3] [--jobs N]

Writes <output_dir>/optuna_<model>/: study.log (Optuna journal; the same command
resumes and runs only the missing trials), trials.csv, and for EVERY fold 1-5 the
selected setting refitted on its training children (experiment_<...>.json +
_model.joblib in <output_dir>/<RESULTS_DIR folder>), which baselines/retrain.py
--select ap reads.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (accuracy_score, auc, average_precision_score, f1_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

N_FOLDS = 5
SEED = 42
MODEL_TYPE = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}
RESULTS_DIR = {"lr": "experiment_results_V3", "rf": "experiment_results_RF_V3", "xgb": "experiment_results_XGB_V3"}


def auprc(y, proba):
    """Area under the precision-recall curve by the trapezoid rule (strats/evaluate.py)."""
    precision, recall, _ = precision_recall_curve(y, proba)
    return auc(recall, precision)


def metrics(y, proba, predicted):
    return {
        "accuracy": accuracy_score(y, predicted),
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "f2": fbeta_score(y, predicted, beta=2, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "auprc": auprc(y, proba),
    }


def load(path, model):
    """Features and labels of one fold, without the child identifier."""
    with pd.HDFStore(path, mode="r") as store:
        X = {part: store[f"X_{part}"] for part in ("train", "val", "test")}
        y = {part: store[f"y_{part}"] for part in ("train", "val", "test")}
    X = {part: x.drop("henkilotunnus", axis=1) for part, x in X.items()}
    if model == "xgb":
        X = {part: x.astype("float32") for part, x in X.items()}
    return X, y


def suggest(trial, model):
    """The search space as Optuna choices; sklearn / XGBoost parameter names."""
    if model == "lr":
        solver = trial.suggest_categorical("solver", ["lbfgs", "liblinear", "saga"])
        # choices that depend on the solver get their own names (Optuna needs fixed choice lists)
        penalty = trial.suggest_categorical(f"penalty_{solver}", {"lbfgs": ["l2", "none"], "liblinear": ["l1", "l2"],
                                                                  "saga": ["l1", "l2", "elasticnet"]}[solver])
        p = {"solver": solver, "penalty": None if penalty == "none" else penalty,
             "C": trial.suggest_float("C", 1e-4, 1e2, log=True),
             "max_iter": trial.suggest_categorical("max_iter", [300, 500, 800]),
             "class_weight": "balanced"}
        if penalty == "elasticnet":
            p["l1_ratio"] = trial.suggest_float("l1_ratio", 0.1, 0.9)
        return p
    if model == "rf":
        depth = trial.suggest_categorical("max_depth", ["none"] + [str(d) for d in range(3, 21)])
        features = trial.suggest_categorical("max_features", ["sqrt", "log2", "none", "0.5", "0.7", "0.8"])
        weight = trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample", "none"])
        return {"n_estimators": trial.suggest_int("n_estimators", 50, 500),
                "max_depth": None if depth == "none" else int(depth),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": None if features == "none" else (float(features) if features[0] == "0" else features),
                "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
                "class_weight": None if weight == "none" else weight}
    return {"n_estimators": trial.suggest_int("n_estimators", 50, 999),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.31),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 9),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            # multiple of the fold's negative/positive ratio: 0.5, 1 or 1.5 x ratio
            "scale_pos_weight_factor": trial.suggest_categorical("scale_pos_weight_factor", [0.5, 1.0, 1.5])}


def estimator(model, params, y_train, n_jobs):
    """The model of one setting for one fold."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    import xgboost as xgb
    if model == "lr":
        return LogisticRegression(**params, random_state=SEED)
    if model == "rf":
        return RandomForestClassifier(**params, random_state=SEED, n_jobs=n_jobs)
    p = dict(params)
    counts = pd.Series(y_train).value_counts()
    p["scale_pos_weight"] = p.pop("scale_pos_weight_factor") * counts[0] / counts[1]
    return xgb.XGBClassifier(**p, random_state=SEED, verbosity=0, eval_metric="logloss", n_jobs=n_jobs,
                             tree_method="hist", device="cpu")


def fold_params(model, params, y_train):
    """The parameters as retrain.py builds the model (XGBoost: scale_pos_weight of this fold)."""
    if model != "xgb":
        return params
    p = dict(params)
    counts = pd.Series(y_train).value_counts()
    p["scale_pos_weight"] = p.pop("scale_pos_weight_factor") * counts[0] / counts[1]
    return p


def journal(path):
    import optuna
    try:  # Optuna >= 4
        from optuna.storages.journal import JournalFileBackend
        return optuna.storages.JournalStorage(JournalFileBackend(path))
    except ImportError:
        return optuna.storages.JournalStorage(optuna.storages.JournalFileStorage(path))


def first_trials(study, n):
    """The first n finished trials of the study, in trial order."""
    import optuna
    return sorted((t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.number)[:n]


def confirm(a, study, work, score):
    """The --top distinct settings of the search on all folds; the best mean validation AP wins.
    Returns imputation, params, that mean and a description of the rule."""
    import optuna
    # only the first --trials finished trials: a longer search cut back to --trials selects
    # as a search of --trials trials would have (TPE with a fixed seed draws the same first trials)
    done = first_trials(study, a.trials)
    done = sorted(done, key=lambda t: -t.value)
    top, seen = [], set()
    for t in done:
        key = json.dumps([t.params["imputation"], t.user_attrs["params"]], sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            top.append((key, t))
        if len(top) == a.top:
            break
    path = os.path.join(work, "confirm.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    other = [k for k in range(1, N_FOLDS + 1) if k not in a.folds]
    rows = []
    for key, t in top:
        imputation, params = t.params["imputation"], t.user_attrs["params"]
        val = dict(zip(map(str, a.folds), t.user_attrs["val_ap"]))
        for k in other:
            if str(k) not in cache.get(key, {}):
                cache.setdefault(key, {})[str(k)] = float(score(k, imputation, params))
                json.dump(cache, open(path, "w"), indent=1)
        val.update({k: cache[key][k] for k in map(str, other)} if other else {})
        rows.append({"trial": t.number, "imputation": imputation, "params": params, "search_value": t.value,
                     "val_ap": val, "mean_val_ap": float(np.mean(list(val.values())))})
        print(f"  trial {t.number}: search {t.value:.4f}, all folds {rows[-1]['mean_val_ap']:.4f}", flush=True)
    best = max(rows, key=lambda r: r["mean_val_ap"])
    rule = f"top {len(rows)} of the search, best mean validation AP over folds {sorted(map(int, best['val_ap']))}"
    json.dump({"rule": rule, "selected": best, "candidates": rows}, open(os.path.join(work, "selected.json"), "w"),
              indent=1, default=float)
    return best["imputation"], best["params"], best["mean_val_ap"], rule


def main():
    import optuna
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODEL_TYPE)
    p.add_argument("imputed_dir")
    p.add_argument("output_dir")
    p.add_argument("--trials", type=int, default=40)
    p.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--top", type=int, default=3, help="settings of the search confirmed on all folds")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="CPU cores to use")
    a = p.parse_args()
    a.jobs = max(1, a.jobs)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    work = os.path.join(a.output_dir, f"optuna_{a.model}")
    os.makedirs(work, exist_ok=True)
    data = {}

    def fold_data(fold, imputation):
        if (fold, imputation) not in data:
            data[fold, imputation] = load(os.path.join(a.imputed_dir, f"imputed_data_90_days_{fold}_{imputation}.h5"),
                                          a.model)
        return data[fold, imputation]

    per_fold = max(1, a.jobs // len(a.folds))

    def score(fold, imputation, params):
        X, y = fold_data(fold, imputation)
        fitted = estimator(a.model, params, y["train"], per_fold if a.model != "lr" else 1)
        fitted.fit(X["train"], y["train"])
        return average_precision_score(y["val"], fitted.predict_proba(X["val"])[:, 1])

    def objective(trial):
        imputation = trial.suggest_categorical("imputation", ["mean", "median"])
        params = suggest(trial, a.model)
        for k in a.folds:  # load in this thread (the folds then run in parallel threads)
            fold_data(k, imputation)
        values = Parallel(n_jobs=len(a.folds), prefer="threads")(
            delayed(score)(k, imputation, params) for k in a.folds)
        trial.set_user_attr("val_ap", [float(v) for v in values])
        trial.set_user_attr("params", {k: v for k, v in params.items()})
        return float(np.mean(values))

    study = optuna.create_study(study_name=f"{a.model}", storage=journal(os.path.join(work, "study.log")),
                                load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    finished = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    print(f"{MODEL_TYPE[a.model]}: {finished} trials finished before, target {a.trials}; folds {a.folds}", flush=True)
    start = time.time()
    while finished < a.trials:
        study.optimize(objective, n_trials=a.trials - finished, catch=(Exception,),
                       callbacks=[lambda s, t: print(f"  trial {t.number}: {t.state.name} "
                                                     f"{'' if t.value is None else f'{t.value:.4f}'}", flush=True)])
        finished = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        if all(t.state != optuna.trial.TrialState.COMPLETE for t in study.trials[-a.trials:]):
            sys.exit("no trial finished: see the errors above")
    last = first_trials(study, a.trials)[-1].number
    trials = study.trials_dataframe()
    trials[trials["number"] <= last].to_csv(os.path.join(work, "trials.csv"), index=False)

    imputation, params, score_all, rule = confirm(a, study, work, score)
    print(f"selected: {imputation}, {params}; {rule}: {score_all:.4f}")
    out_dir = os.path.join(a.output_dir, RESULTS_DIR[a.model])
    os.makedirs(out_dir, exist_ok=True)
    for f in os.listdir(out_dir):  # an earlier selection of this search (e.g. before more trials) goes
        if f.startswith("experiment_90_days_") and "_optuna" in f and f"_rs{SEED}" in f:
            os.remove(os.path.join(out_dir, f))
    for fold in range(1, N_FOLDS + 1):  # the selected setting in every fold
        X, y = fold_data(fold, imputation)
        fp = fold_params(a.model, params, y["train"])
        fitted = estimator(a.model, params, y["train"], a.jobs).fit(X["train"], y["train"])
        result = {"observation_age": f"90_days_{fold}", "imputation_method": imputation,
                  "model_type": MODEL_TYPE[a.model], "best_params": fp,
                  "selection": f"optuna tpe, {a.trials} trials on folds {a.folds}; {rule}",
                  "selection_score": score_all, "search_folds": a.folds,
                  "n_features": X["train"].shape[1], "search_time": time.time() - start,
                  "timestamp": datetime.now().isoformat()}
        for part in ("train", "val", "test"):
            proba = fitted.predict_proba(X[part])[:, 1]
            result[f"{part}_metrics"] = metrics(y[part], proba, (proba >= 0.5).astype(int))
        path = os.path.join(out_dir, f"experiment_90_days_{fold}_{imputation}_optuna{a.trials}_rs{SEED}.json")
        with open(path, "w") as f:
            json.dump(result, f, indent=2, default=float)
        joblib.dump(fitted, path.replace(".json", "_model.joblib"))
        print(f"fold {fold}: validation AP {result['val_metrics']['pr_auc']:.4f}", flush=True)


if __name__ == "__main__":
    main()
