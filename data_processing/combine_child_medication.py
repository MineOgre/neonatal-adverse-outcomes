"""Step 3.1 - Combine the child medication sources.

Brings the medication administration records of the three source systems
(Uranus, Clinisoft, Apotti) into one table with common columns, harmonises
dose units, and computes the dose per kg of body weight.
"""
import logging

import pandas as pd

from paths import CHILD_INFO, CLINISOFT_CORRECTED, PROCESSED, RAW_MEDICATION

logging.basicConfig(level=logging.INFO, format="%(message)s")

COLUMNS = ["henkilotunnus", "start_time", "dose", "dose_unit", "atc_code", "active_substance", "patient_weight"]

ADMINISTRATION_COLUMNS = {
    "annos": "dose",
    "annos_yksikko": "dose_unit",
    "potilas_paino": "patient_weight",
    "alku_hetki": "start_time",
    "vaikuttava_aine": "active_substance",
    "atc_koodi": "atc_code",
}

# Infusion files carry the computed dose in `dose`/`unit`; the recorded values are set aside
INFUSION_COLUMNS = {
    "annos": "dose_",
    "annos_yksikko": "dose_unit_",
    "potilas_paino": "patient_weight",
    "alku_hetki": "start_time_",
    "loppu_hetki": "end_time_",
    "vaikuttava_aine": "active_substance",
    "atc_koodi": "atc_code",
    "unit": "dose_unit",
}

# The Uranus infusion file has no computed start time: each record is one infusion piece
# within a day (infusion_time = loppu_hetki - alku_hetki in hours), so alku_hetki is its start
URANUS_INFUSION_COLUMNS = {**INFUSION_COLUMNS, "alku_hetki": "start_time"}

CLINISOFT_COLUMNS = {
    "givenat": "start_time",
    "givendose": "dose",
    "doseunit": "dose_unit",
    "active_ingredient": "active_substance",
    "bodyvalueatrecordtime": "patient_weight",
}

CLINISOFT_EXTRA_COLUMNS = {
    "vaikuttava_aine": "active_ingredient",
    "annos": "givendose",
    "annos_yksikko": "doseunit",
    "Paino": "bodyvalueatrecordtime",
    "atc_koodi": "atc_code",
    "alku_hetki": "givenat",
}


def read_source(file_name, column_names, source):
    df = pd.read_csv(RAW_MEDICATION / file_name).rename(columns=column_names)
    df = df.loc[:, COLUMNS].sort_values(["henkilotunnus", "start_time"])
    df["source"] = source
    return df


def administration_key(df):
    """Child, preparation, dose and administration time (UTC, to the minute) as one text key."""
    child = df["henkilotunnus"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    dose = pd.to_numeric(df["givendose"], errors="coerce").astype(float).round(4).astype(str)
    time = pd.to_datetime(df["givenat"], errors="coerce", utc=True).dt.floor("min").astype(str)
    return child + "|" + df["preparationid"].astype(str) + "|" + dose + "|" + time


def correct_clinisoft_times(main):
    """Corrected administration times (new_givenat) of CLINISOFT_CORRECTED, matched one to one.

    The corrected file holds part of the preparations only, so the records are kept from
    uudet_laakkeet_clinisoft.csv; a record that matches a corrected one by child,
    preparation, dose and time gets the time moved by the correction (the original text
    format and time zone are kept)."""
    corrected = pd.read_csv(CLINISOFT_CORRECTED, usecols=["henkilotunnus", "preparationid", "givendose",
                                                          "givenat", "new_givenat"])
    old_time = pd.to_datetime(corrected["givenat"], errors="coerce", utc=True)
    new_time = pd.to_datetime(corrected["new_givenat"], errors="coerce", utc=True)
    corrected = corrected.assign(key=administration_key(corrected), shift=new_time - old_time)
    corrected = corrected[corrected["shift"].notna() & (corrected["shift"] != pd.Timedelta(0))]
    ambiguous = corrected.groupby("key")["shift"].nunique() > 1
    corrected = corrected[~corrected["key"].isin(ambiguous.index[ambiguous])].drop_duplicates("key")

    shift = administration_key(main).map(corrected.set_index("key")["shift"])
    hit = shift.notna()
    main.loc[hit, "givenat"] = [str(pd.Timestamp(t) + d) for t, d in zip(main.loc[hit, "givenat"], shift[hit])]
    logging.info(f"Clinisoft times corrected: {int(hit.sum())} of {len(corrected)} corrections "
                 f"({int(ambiguous.sum())} ambiguous left out); records {len(main)}")
    return main


def read_clinisoft():
    clinisoft_columns = ["henkilotunnus", "givenat", "givendose", "doseunit", "active_ingredient",
                         "bodyvalueatrecordtime", "atc_code"]
    main = correct_clinisoft_times(pd.read_csv(RAW_MEDICATION / "uudet_laakkeet_clinisoft.csv"))
    main = main.rename(columns={"vaikuttava_aine": "active_ingredient"})
    extra = pd.read_csv(RAW_MEDICATION / "Antokirjaukset_extra.csv").rename(columns=CLINISOFT_EXTRA_COLUMNS)

    extra = extra.loc[:, clinisoft_columns].sort_values(["henkilotunnus", "givenat"])
    main = main.loc[:, clinisoft_columns].sort_values(["henkilotunnus", "givenat"])

    df = pd.concat([main, extra]).reset_index(drop=True)
    df = df.rename(columns=CLINISOFT_COLUMNS)[COLUMNS]
    df["source"] = "clinisoft"
    return df


def standardize_units(row):
    if row["dose_unit"] == "µg":
        return row["dose"] / 1000, "mg"
    elif row["dose_unit"] == "U":
        return row["dose"], "IU"
    elif row["atc_code"] == "N03AB05" and row["dose_unit"] == "mg":  # fosphenytoin, phenytoin equivalents
        return row["dose"], "mg FE"
    else:
        return row["dose"], row["dose_unit"]


def main():
    # administrations and infusions of each source system, each read once
    df = pd.concat([
        read_source("Uranus_medication.csv", ADMINISTRATION_COLUMNS, "uranus"),
        read_clinisoft(),
        read_source("Apotti_medication.csv", ADMINISTRATION_COLUMNS, "apotti"),
        read_source("Apotti_infusions.csv", INFUSION_COLUMNS, "apotti_inf"),
        read_source("uranus_infusions.csv", URANUS_INFUSION_COLUMNS, "uranus_inf"),
    ], axis=0)

    df[["dose", "dose_unit"]] = df.apply(standardize_units, axis=1, result_type="expand")
    df["dose_per_kg"] = df["dose"] / df["patient_weight"]

    df_child = pd.read_csv(CHILD_INFO, sep=";")
    df = df[df["henkilotunnus"].isin(df_child["henkilotunnus"].unique())]

    df.to_csv(PROCESSED / "combined_med.csv", index=None)

    logging.info(f"Children with medication records: {df['henkilotunnus'].nunique()}")
    logging.info(f"Records by source:\n{df['source'].value_counts()}")


if __name__ == "__main__":
    main()
