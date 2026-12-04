"""Step 10 - Dataset file with the first 60/20/20 split.

Adds the source suffix to the variable names, splits the children 60/20/20
within each outcome class and removes the variables with fewer than 20 records
among the training children. The resulting variable set is used in all folds
(see make_folds.py).
"""
import logging
import os

import numpy as np
import pandas as pd

from paths import DATASET

logging.basicConfig(level=logging.INFO, format="%(message)s")

LAST_AGE_CUT = 7
LAST_OBS_CUT, OBS_NAME = 0.25, "90_days"
MIN_TRAIN_RECORDS = 20
SEED = 123

# Suffix added to the variable names of each source; maternal medication already ends in "_mom"
SOURCE_SUFFIX = {
    "demog": "_demog",
    "growth": "_growth",
    "medication": "_childmed",
    "lab": "_lab",
    "hospital_days": "_ward",
    "diagnosis": "_diagnosis",
}


def drop_zero_medication(df):
    """Remove child medication records with value 0 and records without a value.

    The dataset was built by turning the records into a wide table (one column per
    variable) and back. This gives the same rows, row order (by variable, then child
    and day) and row labels without building the wide table, which needs far more
    memory than the records themselves.
    """
    if df.duplicated(["henkilotunnus", "time_day", "variable"]).any():
        raise ValueError("More than one record for the same child, day and variable.")

    child_days = df[["henkilotunnus", "time_day"]].drop_duplicates().sort_values(["henkilotunnus", "time_day"])
    child_days["row"] = np.arange(len(child_days))
    variables = np.sort(df["variable"].unique())

    df = df.merge(child_days, on=["henkilotunnus", "time_day"])
    df.index = pd.Categorical(df["variable"], categories=variables).codes.astype(np.int64) * len(child_days) + df["row"]
    df.index.name = None
    df = df.sort_index()[["henkilotunnus", "time_day", "variable", "value"]].dropna(subset=["value"])
    return df.loc[~(df["variable"].str.endswith("_childmed") & (df["value"] == 0.0))]


def split_60_20_20(event_info):
    with_outcome = list(event_info[event_info["adverse_outcome"] == 1]["henkilotunnus"])
    without_outcome = list(event_info[event_info["adverse_outcome"] == 0]["henkilotunnus"])
    np.random.seed(SEED)
    np.random.shuffle(with_outcome)
    np.random.shuffle(without_outcome)

    def cut(ids):
        return ids[:int(0.6 * len(ids))], ids[int(0.6 * len(ids)):int(0.8 * len(ids))], ids[int(0.8 * len(ids)):]

    train_pos, valid_pos, test_pos = cut(with_outcome)
    train_neg, valid_neg, test_neg = cut(without_outcome)
    return train_pos + train_neg, valid_pos + valid_neg, test_pos + test_neg


def main():
    df = pd.read_csv(DATASET / f"triplets_AGE_{LAST_AGE_CUT}_OBS_{LAST_OBS_CUT}.cvs")
    event_info = pd.read_csv(DATASET / f"event_info_AGE_{LAST_AGE_CUT}_OBS_{LAST_OBS_CUT}.cvs")

    for source, suffix in SOURCE_SUFFIX.items():
        of_source = df["source"] == source
        df.loc[of_source, "variable"] = df.loc[of_source, "variable"] + suffix
    df = df.drop("source", axis=1)
    logging.info(f"Children: {df['henkilotunnus'].nunique()}")

    df = drop_zero_medication(df)
    logging.info(f"Children after removing empty records: {df['henkilotunnus'].nunique()}")

    event_info = event_info.rename(columns={"time_day": "followup_end_day", "event": "adverse_outcome"})
    train_ids, valid_ids, test_ids = split_60_20_20(event_info)

    train_counts = df[df["henkilotunnus"].isin(train_ids)]["variable"].value_counts()
    keep = train_counts[train_counts >= MIN_TRAIN_RECORDS].index
    n_all = df["variable"].nunique()
    df = df[df["variable"].isin(keep)]
    logging.info(f"Variables kept: {df['variable'].nunique()} / {n_all}")
    logging.info(f"Variables per source:\n"
                 f"{df.groupby(df['variable'].str.rsplit('_', n=1).str[-1])['variable'].nunique().sort_values(ascending=False)}")
    logging.info(f"Children: train={len(train_ids)}, validation={len(valid_ids)}, test={len(test_ids)}")

    os.makedirs(DATASET / "processed", exist_ok=True)
    with pd.HDFStore(f"{DATASET}/processed/offlabel_{OBS_NAME}.h5", mode="w") as store:
        store["df"] = df
        store["event_info"] = event_info
        store["train_ids"] = pd.Series(train_ids, name="id")
        store["valid_ids"] = pd.Series(valid_ids, name="id")
        store["test_ids"] = pd.Series(test_ids, name="id")


if __name__ == "__main__":
    main()
