# Data processing

From raw register extracts to per-source triplet files (`child id, time_day, variable, value`),
which are then combined into the model-ready dataset.

Run each script from the project directory on the secure platform, e.g.
`python data_processing/child_info.py`. File locations are set in `paths.py`. Intermediate files
are written to `saved_processed_data/`, triplet files to `saved_processed_data/triplets/`.

Steps run in the order listed. Steps 5.1 and 5.2 need Spark.

| # | Step | Code | Input | Output |
|---|------|------|-------|--------|
| 1.1 | Child main information: maternal linkage, birth from 2009, age at least seven at retrieval, gestational age | `child_info.py` | `child_newborns.parquet`, two gestational-age files | `child_info.csv` (`;`-separated) |
| 1.2 | Static child information to triplets (time = 0) | `child_info_to_triplets.py` | `child_info.csv` | `triplet_processed_static_child_main_info.csv` |
| 2.1 | Outcome records: first outcome-defining code per child (G80, G40, F70-F73, F78-F79, F84, H53.0-H53.4, H54.0-H54.7, H90), age at that record, outcome class | `outcome_records.py` | `child_diagnoses_other_id.parquet`, `child_info.csv` | `major_diagnoses.csv`, `diagnosis_subtypes_per_child.csv` |
| 2.2 | Diagnoses as model input, to triplets (three-character category, value 1; outcome categories left out) | `diagnoses_to_triplets.py` | `child_diagnoses_other_id.parquet`, `child_info.csv` | `triplet_processed_diagnoses.csv` |
| 3.1 | Combine the child medication sources (administrations and infusions of Uranus, Clinisoft, Apotti); corrected Clinisoft times; harmonise units; dose per kg | `combine_child_medication.py` | medication files of the three source systems, `medication_updated/clinisoft_medication.csv` (corrected times), `child_info.csv` | `combined_med.csv` |
| 3.2 | Map ATC codes to medication groups; drop medication after the first outcome record | `child_medication.py` | `combined_med.csv`, `major_diagnoses.csv`, `child_info.csv` | `child_medications_all.csv`, `child_medications_removed_after_med.csv` |
| 3.3 | Child medication to triplets (daily sum of dose per kg) | `child_medication_to_triplets.py` | `child_medications_removed_after_med.csv` | `triplet_processed_child_medication_data.csv` |
| 4.1 | Maternal medication: link mother to child, keep the pregnancy period, 30-day periods | `maternal_medication.py` | maternal medication parquet, `child_info.csv` | `mother_medication_by_child.csv` |
| 4.2 | Maternal medication to triplets (variable = ATC group + `_mom`, value 1) | `maternal_medication_to_triplets.py` | `mother_medication_by_child.csv` | `triplet_processed_static_child_mother_drug.csv` |
| 5.1 | Laboratory results to numbers; unit harmonisation | `lab_results.py` | `child_multilab_other_id.parquet`, list of non-numerical values, `child_info.csv` | `clean_labs.parquet` |
| 5.2 | Laboratory results to triplets | `lab_to_triplets.py` | `clean_labs.parquet`, `child_info.csv` | `output_triplets/` |
| 6.1 | Growth measurements: cleaning | `growth.py` | `child_measurements_other_id.parquet`, `child_info.csv` | `cleaned_weight_data.csv` |
| 6.2 | Growth measurements to triplets (height, weight, BMI) | `growth_to_triplets.py` | `cleaned_weight_data.csv` | `triplet_processed_weight_data.csv` |
| 7 | Treatment time in hospital, to triplets | `hospital_days.py` | `child_ward_treatment.parquet`, `child_info.csv` | `triplet_processed_hospital_days.csv` |
| 8 | Combine all triplet files; drop records after the first outcome record | `combine_triplets.py` | all triplet files, `major_diagnoses.csv` | `triplets_combined.csv` |
| 9 | Cohort selection: birth weight (or first weight by day 16), a raw record after day 90 in any source, followed to 7 years + 100 days; outcome = first outcome record by age 7 (later = no outcome); first outcome record by day 91 removes the child; inputs up to day 91 | `cohort_selection.py` | `triplets_combined.csv`, `major_diagnoses.csv`, `child_info.csv`, raw diagnoses, laboratory, growth, ward and medication files | `prep_dataset/triplets_AGE_7_OBS_0.25.cvs`, `prep_dataset/event_info_AGE_7_OBS_0.25.cvs` |
| 10 | Source suffix on variable names, first 60/20/20 split, variables with fewer than 20 training records removed | `make_split.py` | the two files of step 9 | `prep_dataset/processed/offlabel_90_days.h5` |
| 11 | Five folds: fold 1 is the split of step 10, folds 2-5 divide the other children by a hash of the identifier | `make_folds.py` | output of step 10 | `prep_dataset/processed/offlabel_90_days_<fold>.h5` |

`paths.py` holds the file locations, `atc.py` the ATC mapping helper, and `spark_session.py` the
Spark configuration.
