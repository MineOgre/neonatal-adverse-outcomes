"""Step 6.2 - Growth measurements to triplets.

One row per child, day and measure (height, weight, BMI).
"""
import logging

import pandas as pd

from paths import PROCESSED, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")


def main():
    df = pd.read_csv(PROCESSED / "cleaned_weight_data.csv")

    df_long = df.melt(id_vars=["henkilotunnus", "time_day"],
                      value_vars=["height", "weight", "BMI"],
                      var_name="variable",
                      value_name="value").dropna()
    df_long["source"] = "growth"

    df_long.to_csv(TRIPLETS / "triplet_processed_weight_data.csv", index=False)

    logging.info(f"Children: {df_long['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_long.shape}")


if __name__ == "__main__":
    main()
