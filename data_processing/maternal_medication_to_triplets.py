"""Step 4.2 - Maternal medication to triplets.

One row per child, 30-day period and medication group; the value is 1 (exposed).
"""
import logging

import pandas as pd

from paths import PROCESSED, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main():
    df = pd.read_csv(PROCESSED / "mother_medication_by_child.csv")

    df = df.sort_values(["lapsi_henkilotunnus", "atc_koodi", "med_time"]).reset_index(drop=True)
    df = df.groupby(["lapsi_henkilotunnus", "atc_koodi", "med_time"]).first().reset_index()

    df.rename(columns={"lapsi_henkilotunnus": "henkilotunnus"}, inplace=True)
    df["time_day"] = df["med_time"]
    df["variable"] = df["atc_koodi"] + "_mom"
    df["value"] = 1

    df = df[["henkilotunnus", "time_day", "variable", "value"]]
    df["source"] = "mother_medication"

    df.to_csv(TRIPLETS / "triplet_processed_static_child_mother_drug.csv", index=False)

    logging.info(f"Children: {df['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
