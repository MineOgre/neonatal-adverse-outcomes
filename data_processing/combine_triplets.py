"""Step 8 - Combine all triplet files.

Reads every triplet file, reduces each to one value per child, day and variable,
stacks them, and drops everything recorded after a child's first outcome record.
"""
import logging
import os

import pandas as pd

from paths import OUTCOME_RECORDS, PROCESSED, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")

KEYS = ["henkilotunnus", "time_day", "variable"]

# (text in the file path, how to combine same-day values, source label); first match wins
FILE_RULES = [
    ("medication", "sum", "medication"),
    ("mother_drug", "first", "mommed"),
    ("child_main", "mean", "demog"),
    ("diagnoses.", "first", "diagnosis"),
    ("output_triplets", "mean", "lab"),
    ("weight_data", "mean", "growth"),
    ("hospital_days", "mean", "hospital_days"),
]


def main():
    dfs = []
    for root, _, files in os.walk(TRIPLETS):
        for file in files:
            if not file.endswith(".csv") or "checkpoint" in file:
                continue
            file_path = os.path.join(root, file)
            for pattern, aggregation, source in FILE_RULES:
                if pattern in file_path:
                    df = pd.read_csv(file_path)
                    df = df.groupby(KEYS, as_index=False)["value"].agg(aggregation)
                    df["source"] = source
                    dfs.append(df)
                    logging.info(f"{file_path}: {source}, {aggregation}, children: {df['henkilotunnus'].nunique()}")
                    break

    df_combined = pd.concat(dfs, ignore_index=True)
    df_combined = df_combined.groupby(KEYS + ["source"], as_index=False)["value"].mean()
    logging.info(f"Combined {len(dfs)} files: {df_combined.shape}")

    # Drop records dated on or after the day of the first outcome record. The dataset was built
    # with ">=": this removes every record of a child whose outcome age is 0.
    df_outcomes = pd.read_csv(OUTCOME_RECORDS)
    merged = df_combined.merge(df_outcomes[["henkilotunnus", "diagnosis_age"]], on="henkilotunnus", how="left")
    after_outcome = (merged["time_day"] >= merged["diagnosis_age"] * 365.25) & merged["diagnosis_age"].notna() & merged["value"].notna()
    merged = merged[~after_outcome]
    merged = merged.drop("diagnosis_age", axis=1)

    merged.to_csv(PROCESSED / "triplets_combined.csv", index=False)

    logging.info(f"Children: {merged['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {merged.shape}")


if __name__ == "__main__":
    main()
