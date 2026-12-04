"""Step 5.1 - Laboratory results: convert recorded results to numbers and harmonise units (Spark).

Numeric results are parsed; positive/negative and similar qualitative results
become 1/-1; blood groups become codes 0-7. Tests whose results cannot be put
on one numeric scale are replaced by their reference status (1 outside the
reference range, -1 inside).
"""
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.functions import col, collect_list, collect_set, expr, lower, regexp_replace, struct, trim, udf, when
from pyspark.sql.types import FloatType, StringType

from paths import CHILD_INFO, OTHER, PROCESSED, RAW_MY
from spark_session import get_spark

# Rows of the non-numerical value list whose values are kept; all others are removed
KEPT_NONNUMERICAL_ROWS = [3, 12, 16, 17, 20, 21, 23, 24, 26, 42, 47, 50, 52, 55, 57, 98, 91, 143, 78, 93, 28, 233, 88,
                          68, 165, 329, 265, 282, 281, 139, 49, 79, 176, 171, 189, 69]

# Tests reported in two units that cannot be converted: split into two variables by unit
SPLIT_BY_UNIT = {
    "fB-B1-Vit": {"nmol/l": "a", "ug/l": "b"},
}

# Tests with one fixed unit
FIXED_UNITS = {
    "S -Adalimu": "ug/ml",
    "S -Vedol": "mg/l",
    "S -Infli": "ug/ml",
    "S -Etane": "mg/l",
}

UNIT_SPELLINGS = {
    "sek": "s",
    "nmol/mmol Krea": "nmol/mmol Krea",
    "nmol/mmol Kr": "nmol/mmol Krea",
    "nmol/mmol Kreaea": "nmol/mmol Krea",
    "nmol/mmol krea": "nmol/mmol Krea",
    "Titteri": "titteri",
    "spot/E6 lymfos.": "spot/E6 PBMC",
    "U/l": "IU/l",
    "U/ml": "IU/ml",
    "kopiot/ml": "kopiota/ml",
}

# (test, recorded unit, factor, target unit)
UNIT_CONVERSIONS = [
    ("P -CMVNh", "kopiota/ml", 0.91, "IU/ml"),
    ("S -EstdioL", "pmol/l", 0.001, "nmol/l"),
    ("S -IgA", "mg/l", 0.001, "g/l"),
    ("S -Leveti", "mg/l", 1/5.88, "umol/l"),
    ("S -PrealbL", "g/l", 1/1000, "mg/l"),
    ("dU-Sitraat", "mg/vrk", 0.00524, "mmol"),
    ("fS-GH", "mU/l", 1/3.0, "ug/l"),
    ("B -6-TGN", "umol/l", 200, "pmol/0.2ml"),
    ("B -6-me-MP", "umol/l", 200, "pmol/0.2ml"),
    ("B -Pb", "umol/l", 1, "µmol/l"),
    ("P -Busulf", "umol/l", 1, "µmol/l"),
    ("E -G6PD", "MU/mol Hb", 1000, "kU/mol"),
    ("P -TnT", "ug/l", 1000, "ng/l"),
    ("S -ASCAbA", "kU/l", 1, "U/ml"),
    ("S -ASCAbG", "kU/l", 1, "U/ml"),
    ("S -ClteAb", "SPU/ml", 1, "IU/ml"),
    ("S -CodiAb", "SPU/ml", 1, "IU/ml"),
    ("S -TyglAb", "IU/ml", 1, "kU/l"),
    ("U -NGAL", "ng/ml", 1, "ug/l"),
]


def clean_and_convert(value):
    """Parse a numeric result, ignoring '<', '>', 'yli' (over), 'alle' (under); decimal comma accepted."""
    try:
        value = value.replace("<", "").replace(">", "").strip()
        value = value.replace("yli", "").replace("alle", "").strip()
        cleaned_value = value.replace(",", ".")
        return float(cleaned_value)
    except ValueError:
        return None


def convert_results(spark):
    df = spark.read.parquet(str(RAW_MY / "child_multilab_other_id.parquet"))
    df_child = (spark.read
                .format("csv")
                .option("header", "true")
                .option("inferSchema", "true")
                .option("sep", ";")
                .load(str(CHILD_INFO)))

    df = df.cache()
    print(f"Lab results: {df.count()}")
    df = df.join(df_child.select("henkilotunnus").distinct(), on="henkilotunnus", how="left_semi")

    df_cleaned = df.withColumn("result", trim(df["result"]))

    # Remove the non-numerical values that carry no usable result
    nonnum_values = pd.read_csv(OTHER / "nonnumerical_value_counts_all.csv")
    values_to_remove = nonnum_values.drop(KEPT_NONNUMERICAL_ROWS)["result"].tolist()
    df_cleaned = df_cleaned.filter(~F.col("result").isin(values_to_remove))

    # Qualitative results: positive 1, negative -1
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when((col("result").contains("pos")) & (~col("result").contains("Rh")), 1)
        .when((col("result").contains("neg")) & (~col("result").contains("Rh")), -1)
        .when((col("result") == "-"), -1)
        .when((col("result").contains("--")), -1)
        .when((col("result") == "+"), 1)
        .when((col("result") == "++"), 1)
        .when((col("result").contains("+++")), 1)
        .when((col("result").contains("++++")), 1)
        .when((col("result").contains("(+)")), 1)
        .when((col("result").contains("NEGAT")), -1)
        .when((col("result").contains("ei tod")), -1)
        .otherwise(None)
    )

    # Plain numbers
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(col("result").rlike("^[+-]?\\d*\\.?\\d+$"), col("result").cast("double"))
        .otherwise(col("cleaned_result"))
    )

    # Numbers with '<', '>' or a decimal comma
    clean_and_convert_udf = udf(clean_and_convert, FloatType())
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(col("cleaned_result").isNull(), clean_and_convert_udf(col("result")))
        .otherwise(col("cleaned_result"))
    )

    # Blood groups
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(col("result") == "O RhD neg", 0)
        .when(col("result") == "O RhD pos", 4)
        .when(col("result") == "A RhD neg", 1)
        .when(col("result") == "A RhD pos", 5)
        .when(col("result") == "B RhD neg", 2)
        .when(col("result") == "B RhD pos", 6)
        .when(col("result") == "AB RhD neg", 3)
        .when(col("result") == "AB RhD pos", 7)
        .otherwise(col("cleaned_result"))
    )

    # "normaali" (normal)
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(col("result") == "normaali", 1)
        .otherwise(col("cleaned_result"))
    )

    # Scientific notation written as "1,2xE5" and similar
    df_cleaned = df_cleaned.withColumn(
        "result", regexp_replace(col("result"), "[xX][eE]", "e")
    ).withColumn(
        "result", regexp_replace(col("result"), ",", ".")
    ).withColumn(
        "result", regexp_replace(col("result"), "[eE] [xX]", "e")
    )
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(col("result").rlike("^[+-]?\\d+(\\.\\d+)?[eE][+-]?\\d+$"), expr("cast(result as double)"))
        .otherwise(col("cleaned_result"))
    )

    # Cultures: no bacterial growth -1, growth 1
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(lower(col("result")).rlike("ei\\s*bakt|ei\\s*kasvua"), -1)
        .otherwise(col("cleaned_result"))
    )
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(lower(col("result")).rlike("bakteereja|bakt.kasvu"), 1)
        .otherwise(col("cleaned_result"))
    )

    # Bacterial counts
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when(col("result").contains(">E5"), 1).otherwise(col("cleaned_result"))
    )
    df_cleaned = df_cleaned.withColumn(
        "cleaned_result",
        when((col("cleaned_result").isNull()) & (lower(col("result")).rlike("sfl|jtk|coli")), -1)
        .otherwise(col("cleaned_result"))
    )

    # Tests with positive/negative results and at least three distinct result values mix
    # qualitative and numeric results: replace them by the reference status
    qualitative = df_cleaned.filter(
        (lower(col("result")).contains("pos") | lower(col("result")).contains("neg")) &
        (~lower(col("result")).contains("rh"))
    )
    study_list = [row["study_abbreviation"] for row in qualitative.select("study_abbreviation").distinct().collect()]
    study_result_dict = (
        df_cleaned.filter(col("study_abbreviation").isin(study_list))
        .select("study_abbreviation", "result", "cleaned_result")
        .distinct()
        .groupBy("study_abbreviation")
        .agg(collect_list(struct("result", "cleaned_result")).alias("result_list"))
        .rdd.map(lambda row: {
            row["study_abbreviation"]: {res["result"]: res["cleaned_result"] for res in row["result_list"]}
        })
        .collect()
    )
    final_dict = {k: v for d in study_result_dict for k, v in d.items()}
    studies = [key for key, value in final_dict.items() if len(value) >= 3]

    df_cleaned = (
        df_cleaned
        .withColumn(
            "cleaned_result",
            F.when(
                F.col("study_abbreviation").isin(studies) &
                (F.col("result_outside_reference_values") == True),
                F.lit(1)
            )
            .when(
                F.col("study_abbreviation").isin(studies) &
                (F.col("result_outside_reference_values") == False),
                F.lit(-1)
            )
            .otherwise(F.col("cleaned_result"))
        )
        .withColumn(
            "unit",
            F.when(
                F.col("study_abbreviation").isin(studies) &
                F.col("result_outside_reference_values").isNotNull(),
                "Ref State"
            )
            .otherwise(F.col("unit"))
        )
    )
    df_cleaned = df_cleaned.filter(
        ~(
            F.col("study_abbreviation").isin(studies) &
            F.col("result_outside_reference_values").isNull() &
            (F.col("cleaned_result") != 1) &
            (F.col("cleaned_result") != -1)
        )
    )

    df_cleaned.write.mode("overwrite").parquet(str(PROCESSED / "almost_clean_labs.parquet"))


def harmonise_units(spark):
    df_cleaned = spark.read.parquet(str(PROCESSED / "almost_clean_labs.parquet"))

    split_by_unit = spark.sparkContext.broadcast(SPLIT_BY_UNIT)

    @udf(returnType=StringType())
    def rename_study(study_abbrev, unit):
        suffixes = split_by_unit.value.get(study_abbrev)
        if suffixes:
            suffix = suffixes.get(unit)
            if suffix:
                return f"{study_abbrev}_{suffix}"
        return study_abbrev

    df_cleaned = df_cleaned.withColumn("study_abbreviation", rename_study(col("study_abbreviation"), col("unit")))

    df_cleaned = df_cleaned.withColumn(
        "unit",
        when(col("study_abbreviation") == "S -Adalimu", FIXED_UNITS["S -Adalimu"])
        .when(col("study_abbreviation") == "S -Vedol", FIXED_UNITS["S -Vedol"])
        .when(col("study_abbreviation") == "S -Infli", FIXED_UNITS["S -Infli"])
        .when(col("study_abbreviation") == "S -Etane", FIXED_UNITS["S -Etane"])
        .otherwise(col("unit"))
    )

    df_cleaned = (
        df_cleaned
        .withColumn("unit", regexp_replace(col("unit"), ",", "."))
        .withColumn("unit", regexp_replace(col("unit"), "leuk", "Leuk"))
        .withColumn("unit", regexp_replace(col("unit"), "/L", "/l"))
        .withColumn("unit", regexp_replace(col("unit"), "_", " "))
        .withColumn("unit", regexp_replace(col("unit"), "PMOL", "pmol"))
        .withColumn("unit", regexp_replace(col("unit"), "Indeksi", "indeksi"))
    )
    df_cleaned = df_cleaned.replace(UNIT_SPELLINGS, subset=["unit"])

    expr_conv_result = F.col("cleaned_result")
    expr_conv_unit = F.col("unit")
    for study, old_u, factor, new_u in UNIT_CONVERSIONS:
        cond = (F.col("study_abbreviation") == study) & (F.col("unit") == old_u)
        expr_conv_result = F.when(cond, F.col("cleaned_result") * factor).otherwise(expr_conv_result)
        expr_conv_unit = F.when(cond, F.lit(new_u)).otherwise(expr_conv_unit)
    df_cleaned = (df_cleaned
                  .withColumn("cleaned_result", expr_conv_result)
                  .withColumn("unit", expr_conv_unit))

    # Tests that still have more than one unit: replace them by the reference status
    units = df_cleaned.groupBy("study_abbreviation").agg(collect_set("unit").alias("unique_units")).toPandas()
    units["num_unique_units"] = units["unique_units"].apply(len)
    study_list = list(units[units["num_unique_units"] > 1].sort_values("num_unique_units").reset_index()["study_abbreviation"])

    df_cleaned = df_cleaned \
        .filter(~((col("study_abbreviation").isin(study_list)) & col("result_outside_reference_values").isNull())) \
        .withColumn(
            "cleaned_result",
            when((col("study_abbreviation").isin(study_list)) & (col("result_outside_reference_values") == "true"), 1)
            .when((col("study_abbreviation").isin(study_list)) & (col("result_outside_reference_values") == "false"), -1)
            .otherwise(col("cleaned_result"))
        ) \
        .withColumn(
            "unit",
            when(col("study_abbreviation").isin(study_list) & col("result_outside_reference_values").isNotNull(), "Ref State")
            .otherwise(col("unit"))
        )

    df_cleaned.write.mode("overwrite").parquet(str(PROCESSED / "clean_labs.parquet"))


def main():
    spark = get_spark("Lab results")
    convert_results(spark)
    harmonise_units(spark)


if __name__ == "__main__":
    main()
