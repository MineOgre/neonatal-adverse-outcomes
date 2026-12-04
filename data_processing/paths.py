"""File locations on the secure platform, relative to the project directory.

Run every script from the project directory, e.g. `python data_processing/child_info.py`.
The two output locations can be redirected with the environment variables
NEO_PROCESSED_DIR and NEO_DATASET_DIR, e.g. to rebuild without touching existing files.
"""
import os
from pathlib import Path

RAW_EN = Path("../Parquet_en")
RAW_FI = Path("../Parquet")
RAW_MY = Path("../MyData")
OTHER = Path("other_files")
PROCESSED = Path(os.environ.get("NEO_PROCESSED_DIR", "saved_processed_data"))
TRIPLETS = PROCESSED / "triplets"

CHILD_INFO = PROCESSED / "child_info.csv"
OUTCOME_RECORDS = PROCESSED / "major_diagnoses.csv"
RAW_MEDICATION = Path("../Medications")
# Clinisoft administrations with corrected times (new_givenat), prepared by a group member
CLINISOFT_CORRECTED = Path("../Data_Preperation/medication_updated/clinisoft_medication.csv")
DATASET = Path(os.environ.get("NEO_DATASET_DIR", "prep_dataset"))
