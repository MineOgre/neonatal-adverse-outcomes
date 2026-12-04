"""Step 3.2 - Child medication.

Maps recorded ATC codes to the study's medication groups, attaches the first
outcome record, and drops medication given after it.
"""
import logging

import pandas as pd

from atc import standardize_atc_codes
from paths import CHILD_INFO, OUTCOME_RECORDS, PROCESSED

logging.basicConfig(level=logging.INFO, format="%(message)s")

CHILD_ATC_CODES = [
    "R03BA", "H02AB02", "H02AB09", "A10AB01", "A10AB05", "R07AA02",
    "N06BC01", "R03BA02", "C01EB16", "C01EB03", "N02AA01", "N02AB03",
    "N01AX03", "N05CM18", "N05CD08", "N05BA06", "N03AA02", "N03AB05",
    "N03AX14",
]


def main():
    df_medications = pd.read_csv(PROCESSED / "combined_med.csv")
    df_child_info = pd.read_csv(CHILD_INFO, sep=";")

    df_medications = standardize_atc_codes(df_medications, "atc_code", CHILD_ATC_CODES, "standardized_atc")
    logging.info(f"Children with medication records: {df_medications['henkilotunnus'].nunique()}")

    df_outcomes = pd.read_csv(OUTCOME_RECORDS)
    df_outcomes.loc[:, "henkilotunnus"] = pd.to_numeric(df_outcomes["henkilotunnus"], errors="coerce").dropna().astype(int)
    df_outcomes = df_outcomes.sort_values("reported_start_time", ascending=True)
    df_first_outcome = df_outcomes.drop_duplicates(subset="henkilotunnus", keep="first")

    merged_df = pd.merge(
        df_medications,
        df_first_outcome[["henkilotunnus", "reported_start_time", "diagnosis_class", "diagnosis_age"]],
        on="henkilotunnus",
        how="left",
    )
    merged_df["start_time"] = pd.to_datetime(merged_df["start_time"])
    merged_df["start_time"] = merged_df["start_time"].dt.tz_localize(None)

    merged_df = pd.merge(merged_df, df_child_info[["henkilotunnus", "birth_time"]],
                         on="henkilotunnus", how="left")
    merged_df = merged_df[~merged_df["birth_time"].isna()]
    logging.info(f"Records of children in the base table: {merged_df.shape}")

    merged_df.to_csv(PROCESSED / "child_medications_all.csv", sep=";", index=None)

    # Children with an outcome record: keep medication up to that record only
    with_outcome = merged_df[~merged_df["reported_start_time"].isna()]
    logging.info(f"Children with an outcome record: {with_outcome['henkilotunnus'].nunique()}")
    with_outcome = with_outcome[with_outcome["start_time"] <= with_outcome["reported_start_time"]]
    logging.info(f"  of whom with medication before it: {with_outcome['henkilotunnus'].nunique()}")

    without_outcome = merged_df[merged_df["reported_start_time"].isna()]

    df_medications = pd.concat([with_outcome, without_outcome], ignore_index=True)
    df_medications.to_csv(PROCESSED / "child_medications_removed_after_med.csv", sep=";", index=None)

    logging.info(f"Children: {df_medications['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_medications.shape}")


if __name__ == "__main__":
    main()
