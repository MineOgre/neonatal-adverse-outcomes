"""Step 3.3 - Child medication to triplets.

One row per child, day and medication group; the value is the summed dose per kg.
"""
import logging

import pandas as pd

from paths import PROCESSED, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main():
    df = pd.read_csv(PROCESSED / "child_medications_removed_after_med.csv", sep=";")

    df["start_time"] = pd.to_datetime(df["start_time"], utc=True).dt.tz_localize(None)
    df["birth_time"] = pd.to_datetime(df["birth_time"], errors="coerce")
    df["time_day"] = (df["start_time"] - df["birth_time"]).dt.days

    df_triplet = df[["henkilotunnus", "time_day", "standardized_atc", "dose_per_kg"]]
    df_triplet = df_triplet.groupby(["henkilotunnus", "time_day", "standardized_atc"],
                                    as_index=False).agg({"dose_per_kg": "sum"})
    df_triplet = df_triplet.rename(columns={"standardized_atc": "variable", "dose_per_kg": "value"})
    df_triplet["source"] = "child_medication"

    df_triplet.to_csv(TRIPLETS / "triplet_processed_child_medication_data.csv", index=False)

    logging.info(f"Children: {df_triplet['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_triplet.shape}")


if __name__ == "__main__":
    main()
