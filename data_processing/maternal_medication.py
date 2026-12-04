"""Step 4.1 - Maternal medication during pregnancy.

Links each mother's medication records to her child, keeps the records that
overlap the pregnancy, and expands them to one row per 30-day period, counted
in days before birth (negative values).
"""
import logging

import numpy as np
import pandas as pd

from atc import standardize_atc_codes
from paths import CHILD_INFO, PROCESSED, RAW_FI

logging.basicConfig(level=logging.INFO, format="%(message)s")

MATERNAL_ATC_CODES = [
    "H02AB02", "H02AB01", "N03A", "N05A", "N05B", "N05C", "N06A",
    "N06B", "N07B", "N06C",
]


def is_during_pregnancy(row):
    pregnancy_start = row["pregnancy_start"]
    delivery_date = row["birth_time"]
    start = row["alku_hetki"]
    end = row["loppu_hetki"]

    if pd.isna(end):  # No end date: the start has to fall within the pregnancy
        return (pregnancy_start <= start) & (start <= delivery_date)
    return not ((end < pregnancy_start) or (start > delivery_date))


def expand_medication_months(df: pd.DataFrame) -> pd.DataFrame:
    """One row per 30-day period between the start and the end of each record."""
    expanded_rows = []
    for _, row in df.iterrows():
        start = int(row["med_time"])
        end = int(row["med_time_end"])
        for t in range(start, end + 1, 30):
            expanded_rows.append({
                "henkilotunnus_x": row["henkilotunnus_x"],
                "atc_koodi": row["atc_koodi"],
                "gestational_days": row["gestational_days"],
                "aiti_henkilotunnus": row["aiti_henkilotunnus"],
                "med_time_month": t,
            })
    return pd.DataFrame(expanded_rows)


def main():
    df_mother = pd.read_parquet(RAW_FI / "aiti_kohortti_laakkeet_08012025.parquet")

    df_mother = standardize_atc_codes(df_mother, "atc_koodi", MATERNAL_ATC_CODES, "standardized_atc")
    df_mother.drop("atc_koodi", axis=1, inplace=True)
    df_mother = df_mother.rename(columns={"standardized_atc": "atc_koodi"}).drop_duplicates()

    df_child = pd.read_csv(CHILD_INFO, sep=";")
    logging.info(f"Children in the base table: {df_child['henkilotunnus'].nunique()}")

    df_child["birth_time"] = pd.to_datetime(df_child["birth_time"])
    df_mother["alku_hetki"] = pd.to_datetime(df_mother["alku_hetki"])
    df_mother["loppu_hetki"] = pd.to_datetime(df_mother["loppu_hetki"])

    df_child["pregnancy_start"] = df_child["birth_time"] - pd.to_timedelta(df_child["gestational_days"], unit="D")

    df_mother = df_mother[df_mother["henkilotunnus"].isin(df_child["aiti_henkilotunnus"].unique())]
    df_merged = df_child.merge(df_mother, left_on="aiti_henkilotunnus", right_on="henkilotunnus")

    # Start of medication in days relative to birth; starts before conception are set to conception
    df_merged["med_time"] = (df_merged["alku_hetki"] - df_merged["birth_time"]).dt.days
    before_pregnancy = df_merged["gestational_days"] < -df_merged["med_time"]
    df_merged.loc[before_pregnancy, "med_time"] = -df_merged[before_pregnancy]["gestational_days"]

    df_pregnancy = df_merged[df_merged.apply(is_during_pregnancy, axis=1)]
    df_pregnancy = df_pregnancy[["henkilotunnus_x", "aiti_henkilotunnus", "birth_time", "gestational_days",
                                 "alku_hetki", "loppu_hetki", "med_time", "atc_koodi"]].copy()

    # End of medication in days relative to birth, not beyond birth
    df_pregnancy.loc[:, "med_time_end"] = (df_merged["loppu_hetki"] - df_merged["birth_time"]).dt.days
    df_pregnancy.loc[df_pregnancy["med_time_end"] > 0, "med_time_end"] = 0

    # Round both to 30-day periods; records without an end date run until birth
    df_pregnancy["med_time"] = (np.round(df_pregnancy["med_time"] / 30) * 30).astype(int)
    has_end = ~df_pregnancy["med_time_end"].isna()
    df_pregnancy.loc[has_end, "med_time_end"] = (np.round(df_pregnancy.loc[has_end, "med_time_end"] / 30) * 30).astype(int)
    df_pregnancy.loc[df_pregnancy["med_time_end"].isna(), "med_time_end"] = 0

    df_pregnancy = expand_medication_months(df_pregnancy).sort_values(["henkilotunnus_x", "med_time_month"]).drop_duplicates()
    df_pregnancy = df_pregnancy[["henkilotunnus_x", "aiti_henkilotunnus", "atc_koodi", "med_time_month", "gestational_days"]]
    df_pregnancy = df_pregnancy.rename(columns={"henkilotunnus_x": "lapsi_henkilotunnus", "med_time_month": "med_time"})

    df_pregnancy.to_csv(PROCESSED / "mother_medication_by_child.csv", index=False)

    logging.info(f"Children with maternal medication: {df_pregnancy['lapsi_henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_pregnancy.shape}")


if __name__ == "__main__":
    main()
