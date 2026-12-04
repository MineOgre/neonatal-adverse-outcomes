"""Step 6.1 - Growth measurements: cleaning.

Weight, height and BMI by age in days, with implausible values removed using
age-specific upper limits.
"""
import logging

import numpy as np
import pandas as pd

from paths import CHILD_INFO, PROCESSED, RAW_EN

logging.basicConfig(level=logging.INFO, format="%(message)s")


def get_age_limits(age_days):
    """Return (max_height_cm, max_weight_kg, age_years) for an age in days.

    Limits broadly follow high WHO/CDC percentiles for ages 0-15 years.
    """
    age_years = age_days / 365.0
    if age_years <= 1:
        return (86, 20, age_years)
    elif age_years <= 2:
        return (100, 25, age_years)
    elif age_years <= 5:
        return (125, 35, age_years)
    elif age_years <= 8:
        return (150, 55, age_years)
    elif age_years <= 11:
        return (170, 80, age_years)
    elif age_years <= 13:
        return (175, 100, age_years)
    elif age_years <= 15:
        return (195, 140, age_years)
    else:
        return (np.nan, np.nan, age_years)


def main():
    df = pd.read_parquet(RAW_EN / "child_measurements_other_id.parquet")
    df_child = pd.read_csv(CHILD_INFO, sep=";")

    df = df[df["henkilotunnus"].isin(df_child["henkilotunnus"])]
    df = df[["henkilotunnus", "weight", "height", "BMI", "measurement_date"]]
    df.drop_duplicates(inplace=True)
    logging.info(f"Measurements of children in the base table: {df.shape}")

    df["measurement_date"] = pd.to_datetime(df["measurement_date"], errors="coerce")
    df_child["birth_time"] = pd.to_datetime(df_child["birth_time"], errors="coerce")

    # Age at measurement in days
    df = df.merge(df_child, on="henkilotunnus", how="left")
    df["time_day"] = (df["measurement_date"] - df["birth_time"]).dt.days
    df["time_day"] = df["time_day"].replace(-1, 0)

    df = df[["henkilotunnus", "time_day", "weight", "height", "BMI"]]
    df = df.dropna(subset=["time_day"])

    df[["max_height", "max_weight", "age_years"]] = df["time_day"].apply(
        lambda x: pd.Series(get_age_limits(x))
    )
    logging.info(f"Before applying limits: {df.shape}")

    # Weight above the limit: drop the measurement
    df = df[df["weight"] <= df["max_weight"]]

    # Height above the limit: blank height and BMI, keep the weight
    logging.info(f"Heights above the limit: {df.loc[df['height'] > df['max_height']].shape}")
    df.loc[df["height"] > df["max_height"], ["height", "BMI"]] = np.nan

    # Implausible BMI: above 40 after age eight, above 30 before
    df.loc[(df["BMI"] > 40) & (df["time_day"] > 8 * 365.25), ["height", "BMI"]] = np.nan
    df.loc[(df["BMI"] > 30) & (df["time_day"] <= 8 * 365.25), ["height", "BMI"]] = np.nan
    logging.info(f"After applying limits: {df.shape}")

    # Measurements dated up to a week before birth are placed on day 0
    df = df[df["time_day"] >= -7]
    df.loc[df["time_day"] < 0, "time_day"] = 0

    df.to_csv(PROCESSED / "cleaned_weight_data.csv", index=False)


if __name__ == "__main__":
    main()
