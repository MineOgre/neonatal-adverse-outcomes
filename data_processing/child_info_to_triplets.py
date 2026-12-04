"""Step 1.2 - Static child information to triplets.

The ten time-fixed covariates, one row per child and variable, with time_day = 0.
Missing values are left out.
"""
import logging

import pandas as pd

from paths import CHILD_INFO, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")

STATIC_VARIABLES = [
    "gender_code", "delivery_type_code", "gestational_days", "birth_weight",
    "birth_height", "birth_head_circumference", "apgar_1min",
    "apgar_5min", "apgar_10min", "number_of_fetuses",
]


def main():
    df_child_info = pd.read_csv(CHILD_INFO, sep=";")

    df_triplet = df_child_info.melt(id_vars=["henkilotunnus"],
                                    value_vars=STATIC_VARIABLES,
                                    var_name="variable",
                                    value_name="value")
    df_triplet["time_day"] = 0
    df_triplet = df_triplet[["henkilotunnus", "time_day", "variable", "value"]]
    df_triplet = df_triplet.dropna()
    df_triplet["source"] = "demog"

    df_triplet.to_csv(TRIPLETS / "triplet_processed_static_child_main_info.csv", index=False)

    logging.info(f"Children: {df_triplet['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_triplet.shape}")


if __name__ == "__main__":
    main()
