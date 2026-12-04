"""Step 2.1 - Outcome records.

Finds, for every child, the first record of an outcome-defining ICD-10 code and
the age at that record. Also writes a per-child summary of which outcome classes
were ever recorded.
"""
import logging

import pandas as pd

from paths import CHILD_INFO, OUTCOME_RECORDS, PROCESSED, RAW_MY

logging.basicConfig(level=logging.INFO, format="%(message)s")

# Outcome classes. Whole three-character categories,
# except visual impairment: only H53.0-H53.4 and H54.0-H54.7 (a code without
# the fourth character does not count). H90.0-H90.8 is the whole H90 category.
OUTCOME_CLASSES = {
    "1": ["G80"],                                     # cerebral palsy
    "2": ["G40"],                                     # epilepsy
    "3": ["F70", "F71", "F72", "F73", "F78", "F79"],  # intellectual disability
    "4": ["F84"],                                     # autism spectrum disorder
    "5": ["H530", "H531", "H532", "H533", "H534",     # visual impairment
          "H540", "H541", "H542", "H543", "H544", "H545", "H546", "H547"],
    "6": ["H90"],                                     # hearing impairment
}

CLASS_NAMES = {
    "1": "cerebral_palsy",
    "2": "epilepsy",
    "3": "intellectual_disability",
    "4": "autism_spectrum_disorder",
    "5": "visual_impairment",
    "6": "hearing_impairment",
}


def assign_class(code):
    code = str(code).upper().replace(".", "").strip()
    for class_id, categories in OUTCOME_CLASSES.items():
        if any(code.startswith(category) for category in categories):
            return class_id
    return "0"


def main():
    df_all = pd.read_parquet(RAW_MY / "child_diagnoses_other_id.parquet")
    logging.info(f"Distinct diagnosis codes: {df_all['diagnosis_code'].nunique()}")

    # As in diagnoses_to_triplets.py: contact time when the reported time is missing, and
    # combined entries (dagger/asterisk pairs, "A+B") split into one row per code
    df_all = df_all.loc[~df_all["diagnosis_code"].isna()].copy()
    no_time = df_all["reported_start_time"].isna()
    df_all.loc[no_time, "reported_start_time"] = df_all.loc[no_time, "contact_start_time"]
    df_all = df_all.assign(diagnosis_code=df_all["diagnosis_code"].str.split(r"[+*]")).explode("diagnosis_code")
    df_all["diagnosis_code"] = df_all["diagnosis_code"].str.replace(r"[#&]", "", regex=True).str.strip()
    df_all = df_all[df_all["diagnosis_code"] != ""]

    df_all["diagnosis_class"] = df_all["diagnosis_code"].apply(assign_class)
    df_major = df_all[df_all["diagnosis_class"] != "0"]
    df_major = df_major.sort_values(by="reported_start_time", ascending=True)

    # First outcome record per child
    df_first = df_major.drop_duplicates(subset=["henkilotunnus"], keep="first")
    df_first = df_first.reset_index(drop=True)

    df_child_info = pd.read_csv(CHILD_INFO, sep=";")
    df_first = pd.merge(df_first, df_child_info[["henkilotunnus", "birth_time"]],
                        on="henkilotunnus", how="left")

    df_first["reported_start_time"] = pd.to_datetime(df_first["reported_start_time"])
    df_first["birth_time"] = pd.to_datetime(df_first["birth_time"])

    # Age at the first outcome record, in years
    df_first["diagnosis_age"] = (df_first["reported_start_time"] - df_first["birth_time"]).dt.days / 365.25
    df_first["diagnosis_age"] = df_first["diagnosis_age"].round(2)

    df_first = df_first.dropna(subset=["diagnosis_age", "diagnosis_class"])
    df_first = df_first[["henkilotunnus", "diagnosis_code", "reported_start_time", "diagnosis_class",
                         "birth_time", "diagnosis_age"]]
    df_first.to_csv(OUTCOME_RECORDS, index=None)

    logging.info(f"Children with an outcome record: {df_first['henkilotunnus'].nunique()}")
    logging.info(f"Shape: {df_first.shape}")

    write_subtype_summary(df_major)


def write_subtype_summary(df_major):
    """One row per child: 0/1 indicator per outcome class, and the first outcome record."""
    df_per_class = df_major.drop_duplicates(subset=["henkilotunnus", "diagnosis_class"])

    child_classes = df_per_class.groupby("henkilotunnus")["diagnosis_class"].apply(set).reset_index()
    for class_id, class_name in CLASS_NAMES.items():
        child_classes[class_name] = child_classes["diagnosis_class"].apply(lambda s: int(class_id in s))
    child_classes["n_diagnosis_types"] = child_classes["diagnosis_class"].apply(len)
    child_classes = child_classes.drop(columns=["diagnosis_class"])

    df_first = df_major.sort_values("reported_start_time").drop_duplicates(subset=["henkilotunnus"], keep="first")
    df_first = df_first[["henkilotunnus", "diagnosis_code", "diagnosis_class", "reported_start_time"]].rename(columns={
        "diagnosis_code": "first_diagnosis_code",
        "diagnosis_class": "first_diagnosis_class",
        "reported_start_time": "first_diagnosis_date",
    })

    df_summary = pd.merge(child_classes, df_first, on="henkilotunnus", how="left")
    df_summary.to_csv(PROCESSED / "diagnosis_subtypes_per_child.csv", index=False)

    # Counts before cohort selection
    logging.info(f"Children with any outcome class: {len(df_summary)}")
    for class_name in CLASS_NAMES.values():
        logging.info(f"  {class_name}: {df_summary[class_name].sum()}")
    logging.info(f"  More than one class: {(df_summary['n_diagnosis_types'] > 1).sum()}")


if __name__ == "__main__":
    main()
