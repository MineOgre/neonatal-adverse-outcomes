"""Step 7 - Treatment time in hospital, to triplets.

One row per child and day in hospital (value 1), counted in days since birth.
The day of discharge is not counted.
"""
import logging

import pandas as pd

from paths import CHILD_INFO, RAW_EN, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")

DATETIME_COLUMNS = [
    "start_time", "end_time",
    "oh_episode_start_time", "oh_episode_end_time",
    "birth_time",
]


def main():
    df_ward = pd.read_parquet(RAW_EN / "child_ward_treatment.parquet")
    df_child = pd.read_csv(CHILD_INFO, sep=";")

    for c in DATETIME_COLUMNS:
        if c in df_ward.columns:
            df_ward[c] = pd.to_datetime(df_ward[c], errors="coerce")
        if c in df_child.columns:
            df_child[c] = pd.to_datetime(df_child[c], errors="coerce")

    df = pd.merge(df_ward, df_child[["henkilotunnus", "birth_time"]],
                  on="henkilotunnus", how="right")

    # Stay times, falling back to the episode times where the stay times are missing
    df["final_start"] = df["start_time"].combine_first(df["oh_episode_start_time"])
    df["final_end"] = df["end_time"].combine_first(df["oh_episode_end_time"])

    df = df.dropna(subset=["henkilotunnus", "birth_time", "final_start", "final_end"]).copy()
    df["start_date"] = df["final_start"].dt.normalize()
    df["end_date"] = df["final_end"].dt.normalize()
    df = df[df["end_date"] >= df["start_date"]]

    # Calendar days of each stay, from admission up to the day before discharge
    df["in_hosp_days"] = df.apply(
        lambda r: pd.date_range(r["start_date"], r["end_date"] - pd.Timedelta(seconds=1), freq="D"),
        axis=1
    )
    long = df[["henkilotunnus", "birth_time", "in_hosp_days"]].explode("in_hosp_days").rename(
        columns={"in_hosp_days": "day"}
    )

    long["time_day"] = (long["day"] - long["birth_time"].dt.normalize()).dt.days.astype("Int64")
    long = long[long["time_day"].notna() & (long["time_day"] >= 0)]

    # Overlapping stays give the same day more than once; keep it once
    df_triplet = (
        long[["henkilotunnus", "time_day"]]
        .drop_duplicates()
        .assign(variable="in_hospital", value=1)
        .sort_values(["henkilotunnus", "time_day"])
        .reset_index(drop=True)
    )
    df_triplet["source"] = "hospital_days"

    df_triplet.to_csv(TRIPLETS / "triplet_processed_hospital_days.csv", index=False)

    logging.info(f"Children: {df_triplet['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_triplet.shape}")


if __name__ == "__main__":
    main()
