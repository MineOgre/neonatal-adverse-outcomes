"""Step 9 - Cohort selection, outcome label and 90-day observation window.

Rules:
1. Birth weight: a child without one gets the first weight measurement if it is
   from day 16 or earlier; children still without a birth weight are removed.
2. Contact after day 90: at least one record after day 90 in any raw source
   (diagnoses incl. outcome codes, laboratory, growth, ward stays, child
   medication); not the model input records, which stop at the first outcome
   record and miss some sources.
3. Found in child_info and at least 7 years + 100 days old at data retrieval.
4. Outcome (event = 1): first outcome record by age 7. A first outcome record
   after age 7 counts as no outcome.
5. Children whose first outcome record is in the observation window (day 91 or
   earlier) are removed.
6. Model inputs: records up to the end of the observation window (0.25 years).

event_time is the day of the first outcome record (event = 1) or of the last raw
contact (event = 0); it is kept for information only.
"""
import logging

import pandas as pd
import pyarrow.dataset as pads

from paths import CHILD_INFO, DATASET, OUTCOME_RECORDS, PROCESSED, RAW_EN, RAW_MEDICATION, RAW_MY

logging.basicConfig(level=logging.INFO, format="%(message)s")

LAST_AGE_CUT = 7
LAST_OBS_CUT = 0.25
MIN_CONTACT_DAY = 90
FOLLOW_UP_BUFFER_DAYS = 100
BIRTH_WEIGHT_MAX_DAY = 16

# name, file, date columns (the latest non-empty one of a record counts)
CONTACT_SOURCES = [
    ("diagnoses", RAW_MY / "child_diagnoses_other_id.parquet", ["reported_start_time", "contact_start_time"]),
    ("laboratory", RAW_MY / "child_multilab_other_id.parquet", ["sample_collection_time"]),
    ("growth", RAW_EN / "child_measurements_other_id.parquet", ["measurement_date"]),
    ("ward stays", RAW_EN / "child_ward_treatment.parquet", ["start_time", "end_time"]),
    ("medication clinisoft", RAW_MEDICATION / "uudet_laakkeet_clinisoft.csv", ["givenat"]),
    ("medication clinisoft extra", RAW_MEDICATION / "Antokirjaukset_extra.csv", ["alku_hetki"]),
    ("medication apotti", RAW_MEDICATION / "Apotti_medication.csv", ["alku_hetki"]),
    ("medication apotti infusions", RAW_MEDICATION / "Apotti_infusions.csv", ["alku_hetki"]),
    ("medication uranus", RAW_MEDICATION / "Uranus_medication.csv", ["alku_hetki"]),
    ("medication uranus infusions", RAW_MEDICATION / "uranus_infusions.csv", ["alku_hetki", "loppu_hetki"]),
]


def norm(ids):
    """One identifier format in every file (some files store them as floats)."""
    return pd.Series(ids).astype(str).str.replace(r"\.0$", "", regex=True).str.strip().values


def to_time(x):
    # pandas 1.x reads format="mixed" as a literal format and silently returns no dates
    if int(pd.__version__.split(".")[0]) >= 2:
        t = pd.to_datetime(x, errors="coerce", format="mixed")
    else:
        t = pd.to_datetime(x, errors="coerce")
    if getattr(t.dt, "tz", None) is not None:
        t = t.dt.tz_convert(None)
    return t


def batches(path, columns):
    if path.suffix == ".parquet":  # a single file or a folder of parts (written by Spark)
        for b in pads.dataset(str(path), format="parquet").to_batches(columns=columns, batch_size=2_000_000):
            yield b.to_pandas()
    else:
        yield from pd.read_csv(path, usecols=columns, chunksize=2_000_000)


def last_contact_day(birth):
    """Day of the last raw record per child, over all contact sources."""
    last = []
    for name, path, time_columns in CONTACT_SOURCES:
        per_child, n_records = [], 0
        for df in batches(path, ["henkilotunnus"] + time_columns):
            df["id"] = norm(df["henkilotunnus"])
            df = df[df["id"].isin(birth.index)]
            t = pd.concat([to_time(df[c]) for c in time_columns], axis=1).max(axis=1)
            day = (t - df["id"].map(birth)).dt.total_seconds() / 86400
            n_records += len(df)
            per_child.append(day.groupby(df["id"]).max())
        source_last = pd.concat(per_child).groupby(level=0).max()
        logging.info(f"  {name}: {n_records} records, children with a record after day {MIN_CONTACT_DAY}: "
                     f"{int((source_last > MIN_CONTACT_DAY).sum())}")
        last.append(source_last)
    return pd.concat(last).groupby(level=0).max()


def report(step, ids, event):
    logging.info(f"{step}: {len(ids)} children, outcome {int(event.reindex(ids).fillna(0).sum())}")


def main():
    df_combined = pd.read_csv(PROCESSED / "triplets_combined.csv")
    df_combined["id"] = norm(df_combined["henkilotunnus"])
    child = pd.read_csv(CHILD_INFO, sep=";")
    child["id"] = norm(child["henkilotunnus"])
    child = child.drop_duplicates("id").set_index("id")
    outcomes = pd.read_csv(OUTCOME_RECORDS)
    outcomes["id"] = norm(outcomes["henkilotunnus"])
    outcome_age = outcomes.drop_duplicates("id").set_index("id")["diagnosis_age"]
    event = (outcome_age <= LAST_AGE_CUT).astype(int)

    ids = pd.Index(df_combined["id"].unique())
    report("0. children with a model input record", ids, event)

    # 1. Birth weight, or the first weight measurement by day 16
    has_birth_weight = set(df_combined.loc[df_combined["variable"] == "birth_weight", "id"])
    weights = df_combined[(df_combined["variable"] == "weight") & ~df_combined["id"].isin(has_birth_weight)]
    first_weight = weights.loc[weights.groupby("id")["time_day"].idxmin()]
    first_weight = first_weight[first_weight["time_day"] <= BIRTH_WEIGHT_MAX_DAY]
    df_combined.loc[first_weight.index, ["variable", "source", "time_day"]] = ["birth_weight", "demog", 0]
    logging.info(f"birth weight taken from the first weight measurement: {len(first_weight)}")
    ids = ids[ids.isin(has_birth_weight | set(first_weight["id"]))]
    report("1. with a birth weight", ids, event)

    # 2. Contact after day 90 in any raw source
    birth = to_time(child["birth_time"]).reindex(ids)
    logging.info("raw sources:")
    last_day = last_contact_day(birth)
    ids = ids[ids.isin(last_day.index[last_day > MIN_CONTACT_DAY])]
    report(f"2. raw record after day {MIN_CONTACT_DAY}", ids, event)

    # 3. Found in child_info and followed long enough
    ids = ids[ids.isin(child.index)]
    ids = ids[child.loc[ids, "last_age"].values >= LAST_AGE_CUT * 365.25 + FOLLOW_UP_BUFFER_DAYS]
    report(f"3. at least {LAST_AGE_CUT} years + {FOLLOW_UP_BUFFER_DAYS} days at retrieval", ids, event)

    # 4.-5. Label; first outcome record in the observation window removes the child
    window_days = int(LAST_OBS_CUT * 365.25)
    age = outcome_age.reindex(ids)
    in_window = (age * 365.25 <= window_days).values
    logging.info(f"first outcome record by day {window_days} (removed): {int(in_window.sum())}; "
                 f"first outcome record after age {LAST_AGE_CUT} (no outcome): {int((age > LAST_AGE_CUT).sum())}")
    ids = ids[~in_window]
    report(f"5. no outcome record by day {window_days}", ids, event)

    event_info = pd.DataFrame({"id": ids, "event": event.reindex(ids).fillna(0).astype(int).values})
    outcome_day = (outcome_age.reindex(ids) * 365.25).values
    event_info["event_time"] = pd.Series(outcome_day).where(event_info["event"] == 1,
                                                            last_day.reindex(ids).values).astype(int)
    logging.info(f"cohort: {len(event_info)} children, outcome {int(event_info['event'].sum())} "
                 f"({100 * event_info['event'].mean():.1f}%)")

    # 6. Model inputs in the observation window
    df_triplets = df_combined[df_combined["id"].isin(ids) & (df_combined["time_day"] <= LAST_OBS_CUT * 365.25)]
    df_triplets = df_triplets[["henkilotunnus", "time_day", "variable", "value", "source"]]
    logging.info(f"variables in the window: {df_triplets['variable'].nunique()}")

    id_to_original = df_combined.drop_duplicates("id").set_index("id")["henkilotunnus"]
    event_info["henkilotunnus"] = id_to_original.reindex(event_info["id"]).values
    event_info = event_info[["henkilotunnus", "event_time", "event"]]

    DATASET.mkdir(parents=True, exist_ok=True)
    df_triplets.to_csv(DATASET / f"triplets_AGE_{LAST_AGE_CUT}_OBS_{LAST_OBS_CUT}.cvs", index=None)
    event_info.to_csv(DATASET / f"event_info_AGE_{LAST_AGE_CUT}_OBS_{LAST_OBS_CUT}.cvs", index=None)


if __name__ == "__main__":
    main()
