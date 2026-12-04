"""Step 5.2 - Laboratory results to triplets (Spark).

One row per result: child, test, value, and age in days at sample collection.
"""
from pyspark.sql import functions as F

from paths import CHILD_INFO, PROCESSED, TRIPLETS
from spark_session import get_spark


def main():
    spark = get_spark("Lab triplets")

    df_cleaned = spark.read.parquet(str(PROCESSED / "clean_labs.parquet"))
    df_child = (spark.read
                .option("header", True)
                .option("inferSchema", True)
                .option("sep", ";")
                .csv(str(CHILD_INFO)))
    df_child = df_child.filter(F.col("last_age") >= 7 * 365.25)

    df = df_cleaned.join(df_child, on="henkilotunnus", how="left")
    df = df.withColumn("age_in_days", F.datediff(F.col("sample_collection_time"), F.col("birth_time")))
    df = df.select("henkilotunnus", "sample_collection_time", "birth_time", "study_abbreviation", "unit",
                   "cleaned_result", "age_in_days")
    df = df.dropna(subset=["age_in_days"])

    df_triplets = df.select(
        F.col("henkilotunnus"),
        F.col("study_abbreviation").alias("variable"),
        F.col("cleaned_result").alias("value"),
        F.col("age_in_days").alias("time_day"),
        F.lit("lab").alias("source"),
    )

    # Samples dated the day before birth are placed on day 0; earlier ones are dropped
    df_triplets = df_triplets.filter(F.col("time_day") >= -1)
    df_triplets = df_triplets.withColumn(
        "time_day",
        F.when(F.col("time_day") == -1, 0).otherwise(F.col("time_day"))
    )

    df_triplets.coalesce(1).write.option("header", "true").mode("overwrite").csv(str(TRIPLETS / "output_triplets"))


if __name__ == "__main__":
    main()
