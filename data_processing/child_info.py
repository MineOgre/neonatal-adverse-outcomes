"""Step 1.1 - Child main information.

Builds the base table of children: one row per child with birth characteristics,
restricted to children born from 2009 onwards who were at least seven years old
at data retrieval.
"""
import logging
import re

import pandas as pd
from pandas.tseries.offsets import DateOffset

from paths import CHILD_INFO, OTHER, RAW_EN

logging.basicConfig(level=logging.INFO, format="%(message)s")

RETRIEVAL_DATE = pd.Timestamp("2024-11-06")
FIRST_BIRTH_DATE = "2009-01-01"
MIN_AGE_DAYS = 365.25 * 7
MAX_GESTATIONAL_DAYS = 46 * 7
DEFAULT_GESTATIONAL_DAYS = 40 * 7

DROPPED_COLUMNS = [
    "sh_episode_id", "mother_sh_episode_id", "birth_unit_code", "birth_unit_description",
    "gender_description", "delivery_type_description", "source_system",
]


def gestational_age_to_days(gestation_str):
    """Convert a gestational age written as weeks+days (e.g. "36+3") to days."""
    match = re.match(r"(\d+)\+(\d+)", str(gestation_str))
    if match:
        weeks, days = int(match.group(1)), int(match.group(2))
        return weeks * 7 + days
    return None


def main():
    df = pd.read_parquet(RAW_EN / "child_newborns.parquet")
    logging.info(f"Children in raw data: {df['henkilotunnus'].nunique()}")

    # Birth years recorded as 1920 are 2020 entered with the wrong century
    mask = df["birth_time"].dt.year == 1920
    df.loc[mask, "birth_time"] = df.loc[mask, "birth_time"] + DateOffset(years=100)

    df = df.rename(columns={"mother_personal_id": "aiti_henkilotunnus"})
    df = df.drop(DROPPED_COLUMNS, axis=1)

    df = df[df["aiti_henkilotunnus"] != "not_in_scope"]
    logging.info(f"With maternal linkage: {df['henkilotunnus'].nunique()}")

    df["aiti_henkilotunnus"] = pd.to_numeric(df["aiti_henkilotunnus"], errors="coerce").astype(int)
    df = df.drop_duplicates(["henkilotunnus", "aiti_henkilotunnus"])
    df["henkilotunnus"] = pd.to_numeric(df["henkilotunnus"], errors="coerce").astype(int)

    df = df[~df["birth_time"].isna()]
    logging.info(f"With known birth time: {df['henkilotunnus'].nunique()}")

    # Age in days at data retrieval
    df["last_age"] = (RETRIEVAL_DATE - df["birth_time"]).dt.days
    df = df[(df["birth_time"] >= FIRST_BIRTH_DATE) & (df["last_age"] >= MIN_AGE_DAYS)]
    logging.info(f"At least seven years old at retrieval: {df['henkilotunnus'].nunique()}")

    df["gestational_days"] = df["gestational_age"].apply(gestational_age_to_days)
    df = df[~(df["gestational_days"] > MAX_GESTATIONAL_DAYS)]
    logging.info(f"Gestational age at most 46 weeks: {df['henkilotunnus'].nunique()}")

    # Missing gestational age: take it from the supplementary file, otherwise assume 40 weeks
    gest_ages = pd.read_csv(OTHER / "gest_age_for_Mine.csv")
    df = df.merge(gest_ages[["henkilotunnus", "gestaatio_ika_pva"]], on="henkilotunnus", how="left",
                  suffixes=("", "_imputed"))
    df["gestational_days"] = df["gestational_days"].fillna(df["gestaatio_ika_pva"])
    df["gestational_days"] = df["gestational_days"].fillna(DEFAULT_GESTATIONAL_DAYS)

    # Corrected gestational ages received later replace the values above
    corrected = pd.read_csv(OTHER / "all_new_gestational_ages.csv")
    df.set_index("henkilotunnus", inplace=True)
    corrected.set_index("henkilotunnus", inplace=True)
    df.update(corrected)
    df.reset_index(inplace=True)

    df.to_csv(CHILD_INFO, sep=";", index=None)

    logging.info(f"Children: {df['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df.shape}")
    logging.info(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
