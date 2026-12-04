"""Static features for the baseline models (logistic regression, random forest, XGBoost).

For each fold file offlabel_90_days_<fold>.h5, one row per child with one summary
value per variable over the first 90 days:
  - maternal medication (_mom) and diagnoses (_diagnosis): maximum (1 if ever recorded)
  - child medication (_childmed) and ward (_ward): sum over the days
  - six labs: maximum; two labs: minimum (MAX_LABS, MIN_LABS)
  - all other variables: last value
Missing Apgar scores are filled by the clinical rules and head circumference and
birth length get a "not recorded" column, as for STraTS (strats/covariates.py);
a diagnosis, medication or ward stay the child does not have is 0 (it is stored only
when recorded, so the imputer would fill it with the mean of the recorded values, 1,
and every such column would be constant), and so is a qualitative
lab the child was not tested for (training values only -1/1, negative/positive, or a
single value: the mean would read as a result); other missing values are filled with
the training mean or median, and every column is standardised with the training mean
and SD. Written to
<output>/imputed_data_90_days_<fold>_<method>.h5.

    python baselines/make_features.py <output_dir> [--covariates-only | --two-window]

--covariates-only keeps only the time-fixed covariates (_demog variables, the
ones STraTS takes as its static input), for a reference model of what birth
and demographic facts alone predict. optuna_tune.py and retrain.py run on the
output folder unchanged.

--two-window summarises the child's time-varying variables twice, the same way:
over days 0-30 (columns ending _w1; records before birth included) and over the
rest of the window (_w2). The time-fixed variables (_demog, _mom) appear once.
A window's column is dropped if no training child has a record of it in that
window (it could not be filled); the other window keeps its column. Gives the
baseline models coarse temporal resolution without hand-made temporal
features (no counts, slopes or differences). One more column, any_record_w2,
is 1 if the child has any record after day 30: most children have none, and
their filled _w2 values (training means, taken from the children still in
hospital) would otherwise look like recorded ones.
"""
import argparse
import logging
import os
import sys

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_processing"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "strats"))
from covariates import fill_covariates  # noqa: E402
from paths import DATASET  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

N_FOLDS = 5
METHODS = ["mean", "median"]
MAX_LABS = ["S -Fenob_lab", "P -Krea_lab", "cB-Bil_lab", "P -AFOS_lab", "cB-pCO2_lab", "P -AntiFXa_lab"]
MIN_LABS = ["cB-pH_lab", "cB-HCO3-St_lab"]
COVARIATE_SUFFIX = "_demog"  # as STATIC_SUFFIX in strats/data.py
FIXED_SUFFIXES = (COVARIATE_SUFFIX, "_mom")  # not split into windows
BORDER_DAY = 30  # --two-window: window 1 is time_day <= BORDER_DAY


ABSENT_IS_ZERO = ("_mom", "_diagnosis", "_childmed", "_ward")  # stored only when recorded


def fill_absent(features, train_rows):
    """0 for what the child has no record of: diagnoses, medications, ward stays, and labs
    whose training values are only -1/1 or a single value (qualitative tests). Both windows."""
    windows = ("", "_w1", "_w2")
    columns = [c for c in features.columns if c.endswith(tuple(s + w for s in ABSENT_IS_ZERO for w in windows))]
    for c in features.columns:
        if c.endswith(tuple("_lab" + w for w in windows)):
            seen = set(features.loc[train_rows, c].dropna().unique())
            if len(seen) <= 1 or seen <= {-1, 1}:
                columns.append(c)
    features = features.copy()
    features[columns] = features[columns].fillna(0)
    return features


def summarise(df):
    """One value per child and variable."""
    any_record = df["variable"].str.endswith(("_mom", "_diagnosis"))
    counted = df["variable"].str.endswith(("_childmed", "_ward"))
    use_max = df["variable"].isin(MAX_LABS) & ~any_record & ~counted
    use_min = df["variable"].isin(MIN_LABS) & ~any_record & ~counted
    use_last = ~any_record & ~counted & ~use_max & ~use_min

    def by_child_variable(mask, sort=False):
        part = df.loc[mask]
        if sort:
            part = part.sort_values(["henkilotunnus", "variable", "time_day"])
        return part.groupby(["henkilotunnus", "variable"])["value"]

    parts = [
        by_child_variable(counted, sort=True).sum(),
        by_child_variable(use_last, sort=True).last(),
        by_child_variable(any_record).max(),
        by_child_variable(use_max).max(),
        by_child_variable(use_min).min(),
    ]
    summary = pd.concat([p.reset_index() for p in parts], ignore_index=True)
    features = summary.pivot(index="henkilotunnus", columns="variable", values="value")
    masks = features.notna().astype(int).add_prefix("mask_").reset_index()
    masks.columns.name = "variable"
    return features.reset_index(), masks


def impute_and_scale(method, X_train, X_val, X_test):
    """Fill missing values and standardise, fitted on the training children only."""
    imputer = SimpleImputer(strategy=method)
    scaler = StandardScaler()
    columns = list(X_train.columns.drop("henkilotunnus"))
    scaler.fit(imputer.fit(X_train[columns]).transform(X_train[columns]))

    def apply(X):
        values = scaler.transform(imputer.transform(X[columns]))
        return pd.concat([X[["henkilotunnus"]], pd.DataFrame(values, columns=columns, index=X.index)], axis=1)

    return apply(X_train), apply(X_val), apply(X_test), {"imputer": imputer, "scaler": scaler}


def keep_covariates(features, masks):
    columns = [c for c in features.columns if c.endswith(COVARIATE_SUFFIX)]
    if not columns:
        raise ValueError(f"No {COVARIATE_SUFFIX} variables in the data.")
    return features[["henkilotunnus"] + columns], masks[["henkilotunnus"] + ["mask_" + c for c in columns]]


def two_windows(df):
    """summarise() of the time-fixed variables, then of each window; one row per child."""
    fixed = df["variable"].str.endswith(FIXED_SUFFIXES)
    early = df["time_day"] <= BORDER_DAY
    children = pd.DataFrame({"henkilotunnus": sorted(df["henkilotunnus"].unique())})
    features, masks = children, children
    for part, suffix in ((fixed, ""), (~fixed & early, "_w1"), (~fixed & ~early, "_w2")):
        f, m = summarise(df[part])
        rename = {c: c + suffix for c in f.columns if c != "henkilotunnus"}
        features = features.merge(f.rename(columns=rename), on="henkilotunnus", how="left")
        masks = masks.merge(m.rename(columns={"mask_" + k: "mask_" + v for k, v in rename.items()}),
                            on="henkilotunnus", how="left")
        if suffix:
            logging.info(f"  window {suffix[2:]}: {int(part.sum())} records, "
                         f"{df.loc[part, 'henkilotunnus'].nunique()} children, {len(rename)} variables")
    features["any_record_w2"] = features["henkilotunnus"].isin(
        df.loc[~fixed & ~early, "henkilotunnus"]).astype(int)
    masks = masks.fillna(0)
    masks[masks.columns[1:]] = masks[masks.columns[1:]].astype(int)
    return features, masks


def drop_empty_in_training(features, masks, train_rows):
    """Window columns without any training child's value (they cannot be filled)."""
    columns = [c for c in features.columns if c.endswith(("_w1", "_w2"))]
    empty = [c for c in columns if features.loc[train_rows, c].isna().all()]
    logging.info(f"  dropped (no training child in that window): "
                 f"{sum(c.endswith('_w1') for c in empty)} from window 1, {sum(c.endswith('_w2') for c in empty)} "
                 f"from window 2")
    return features.drop(columns=empty), masks.drop(columns=["mask_" + c for c in empty])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--covariates-only", dest="covariates_only", action="store_true")
    p.add_argument("--two-window", dest="two_window", action="store_true")
    a = p.parse_args()
    if a.covariates_only and a.two_window:
        p.error("--covariates-only and --two-window exclude each other")
    output = a.output
    os.makedirs(output, exist_ok=True)

    for fold in range(1, N_FOLDS + 1):
        with pd.HDFStore(f"{DATASET}/processed/offlabel_90_days_{fold}.h5", mode="r") as store:
            df = store["df"]
            event_info = store["event_info"]
            ids = {part: store[key].tolist() for part, key in
                   (("train", "train_ids"), ("val", "valid_ids"), ("test", "test_ids"))}

        features, masks = two_windows(df) if a.two_window else summarise(df)
        if a.covariates_only:
            features, masks = keep_covariates(features, masks)
        # Labels are taken by row position, so event_info must list the children
        # in the same order as the feature table.
        if not (event_info.index.equals(pd.RangeIndex(len(event_info)))
                and event_info["henkilotunnus"].tolist() == features["henkilotunnus"].tolist()):
            raise ValueError("event_info is not in the order of the feature table: labels would not match.")
        labels = event_info["adverse_outcome"]
        logging.info(f"Fold {fold}: {len(features)} children, {features.shape[1] - 1} variables"
                     + (f" ({', '.join(features.columns[1:])})" if a.covariates_only else ""))

        rows = {part: features["henkilotunnus"].isin(part_ids) for part, part_ids in ids.items()}
        if a.two_window:
            features, masks = drop_empty_in_training(features, masks, rows["train"])
        features = fill_absent(features, rows["train"])
        covariates = [c for c in features.columns if c.endswith(COVARIATE_SUFFIX)]
        filled = fill_covariates(features[covariates], rows["train"].values, fill_others=False)
        features = features.copy()
        for c in filled.columns:  # the covariates keep their place, flags come last
            features[c] = filled[c]
        handlers = {}
        for method in METHODS:
            path = os.path.join(output, f"imputed_data_90_days_{fold}_{method}.h5")
            if os.path.exists(path):
                raise FileExistsError(f"{path} exists; choose an empty output directory.")
            X_train, X_val, X_test, handlers[method] = impute_and_scale(
                method, features[rows["train"]], features[rows["val"]], features[rows["test"]])
            with pd.HDFStore(path, mode="w") as store:
                store["X_train"], store["X_val"], store["X_test"] = X_train, X_val, X_test
                for part in ("train", "val", "test"):
                    store[f"y_{part}"] = labels[rows[part]]
                    store[f"masks_{part}"] = masks[rows[part]]
                store["observation_age"] = pd.Series([f"90_days_{fold}"])
                store["imputation_method"] = pd.Series([method])
                store["time_label"] = pd.Series([f"90 days {fold}"])
                store["cutoff_name"] = pd.Series([f"90_days_{fold}"])
                for part in ("train", "val", "test"):
                    store[f"{part}_ids"] = pd.Series(ids[part])
        joblib.dump(handlers, os.path.join(output, f"imputation_handlers_90_days_{fold}.joblib"))


if __name__ == "__main__":
    main()
