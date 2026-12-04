"""Step 2.2 - Diagnoses as model input, to triplets.

All diagnoses of the children except the outcome-defining categories and the
excluded ICD-10 chapters. Acute, repeatable conditions are kept once per
calendar month, all other diagnoses once per child. The variable is the
three-character ICD-10 category, the value is 1.
"""
import logging
import re

import pandas as pd

from paths import CHILD_INFO, RAW_MY, TRIPLETS

logging.basicConfig(level=logging.INFO, format="%(message)s")

# Outcome-defining categories, removed from the inputs as whole three-character
# categories (also H53.5-H53.9 and H54.8-H54.9, which are not outcomes, so that
# no input variable carries an outcome category name)
OUTCOME_CATEGORIES = ["G80", "G40", "F70", "F71", "F72", "F73", "F78", "F79", "F84", "H53", "H54", "H90"]

# Chapters not used as inputs: pregnancy and childbirth (O), symptoms and signs (R),
# external causes (V, X, Y), special-purpose codes (U)
EXCLUDED_CHAPTERS = ["O", "R", "V", "X", "Y", "U"]

# Liveborn singleton, born in hospital: recorded for nearly every child
EXCLUDED_CODE = "Z38.0"


def is_repeatable(code):
    """True for acute conditions that can recur and are kept once per calendar month."""
    base = code.split(".")[0]
    if re.fullmatch(r"A0[0-9]", base): return True            # A00-A09
    if re.fullmatch(r"B[0-9][0-9]", base): return True        # B00-B99
    if re.fullmatch(r"G0[0-9]", base): return True            # G00-G09
    if re.fullmatch(r"H10", base): return True                # H10
    if re.fullmatch(r"J[0-1][0-9]|J2[0-2]", base): return True  # J00-J22
    if re.fullmatch(r"K3[5-8]", base): return True            # K35-K38
    if re.fullmatch(r"K65", base): return True                # K65
    if re.fullmatch(r"L0[0-8]", base): return True            # L00-L08
    if base in ("N10", "N30", "N39"): return True
    if re.fullmatch(r"[ST][0-9][0-9]", base): return True     # S00-T99
    return False


def main():
    df_all = pd.read_parquet(RAW_MY / "child_diagnoses_other_id.parquet")
    df_child = pd.read_csv(CHILD_INFO, sep=";")

    df = pd.merge(df_all, df_child[["henkilotunnus", "birth_time"]], on="henkilotunnus", how="right")
    logging.info(f"Distinct diagnosis codes: {df['diagnosis_code'].nunique()}")

    df = df.loc[~df["diagnosis_code"].isna()]
    no_time = df["reported_start_time"].isna()
    df.loc[no_time, "reported_start_time"] = df.loc[no_time, "contact_start_time"]

    # Long entries without a dot are not ICD-10 codes
    not_a_code = (df["diagnosis_code"].str.len() > 6) & (~df["diagnosis_code"].str.contains(r"\.", na=False))
    df = df.loc[~not_a_code]
    df = df.reset_index(drop=True)

    # Combined entries (dagger/asterisk pairs, "A+B") become one row per code
    df = df.assign(diagnosis_code=df["diagnosis_code"].str.split(r"[+*]")).explode("diagnosis_code")
    df["diagnosis_code"] = df["diagnosis_code"].str.strip()
    df = df[df["diagnosis_code"] != ""]
    df["diagnosis_code"] = df["diagnosis_code"].str.replace(r"[#&]", "", regex=True)

    df["diagnosis_code"] = df["diagnosis_code"].astype(str)
    df = df[~df["diagnosis_code"].str.upper().str[:3].isin(OUTCOME_CATEGORIES)]
    for chapter in EXCLUDED_CHAPTERS:
        df = df[~df["diagnosis_code"].str.startswith(chapter, na=False)]

    df = df.copy()
    df["reported_start_time"] = pd.to_datetime(df["reported_start_time"])
    df["year_month"] = df["reported_start_time"].dt.to_period("M")

    repeatable = df["diagnosis_code"].apply(is_repeatable)
    df_repeatable = (
        df[repeatable]
        .sort_values("reported_start_time")
        .drop_duplicates(subset=["henkilotunnus", "year_month", "diagnosis_code"], keep="first")
    )
    df_other = (
        df[~repeatable]
        .sort_values("reported_start_time")
        .drop_duplicates(subset=["henkilotunnus", "diagnosis_code"], keep="first")
    )
    df = (
        pd.concat([df_other, df_repeatable], axis=0)
        .sort_values(["henkilotunnus", "reported_start_time"])
        .reset_index(drop=True)
    )

    df = df[df["diagnosis_code"] != EXCLUDED_CODE]
    logging.info(f"Diagnosis records kept: {df.shape[0]}, children: {df['henkilotunnus'].nunique()}")

    df["birth_time"] = pd.to_datetime(df["birth_time"])
    df["time_day"] = (df["reported_start_time"] - df["birth_time"]).dt.days
    df["variable"] = df["diagnosis_code"].str[:3]
    df["value"] = 1

    triplets = df[["henkilotunnus", "variable", "value", "time_day"]].reset_index(drop=True)
    triplets["source"] = "diagnosis"
    triplets = triplets[~triplets["variable"].isna()]
    triplets.loc[triplets["time_day"] < 0, "time_day"] = 0
    triplets = triplets.sort_values(["henkilotunnus", "variable", "time_day"]).drop_duplicates(keep="first")

    triplets.to_csv(TRIPLETS / "triplet_processed_diagnoses.csv", index=False)

    logging.info(f"Children: {triplets['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {triplets.shape}")


if __name__ == "__main__":
    main()
