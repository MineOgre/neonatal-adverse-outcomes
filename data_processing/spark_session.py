"""Spark session for the laboratory steps, configured for the secure platform."""
import glob
import os
import os.path as op
import sys

import pyspark
from pyspark.sql import SparkSession

SYSTEM_JAVA = "/usr/lib/jvm/java-11-openjdk-amd64"


def get_spark(app_name):
    # Java 11 of the platform; in an environment with its own Java (conda openjdk), that one is used
    if op.isdir(SYSTEM_JAVA):
        os.environ["JAVA_HOME"] = SYSTEM_JAVA
        os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ["PATH"]
    elif op.exists(op.join(sys.prefix, "bin", "java")):
        os.environ["JAVA_HOME"] = sys.prefix
        os.environ["PATH"] = op.join(sys.prefix, "bin") + ":" + os.environ["PATH"]
    os.environ.pop("CLASSPATH", None)

    # Spark has to use the same Python as the driver
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

    # Spark's bundled Log4j jars
    spark_jars_dir = op.join(op.dirname(pyspark.__file__), "jars")
    log4j_core = sorted(glob.glob(op.join(spark_jars_dir, "log4j-core-*.jar")))[-1]
    log4j_api = sorted(glob.glob(op.join(spark_jars_dir, "log4j-api-*.jar")))[-1]

    os.environ["PYSPARK_SUBMIT_ARGS"] = (
        f"--driver-memory 16g "
        f"--conf spark.driver.extraClassPath={log4j_core}:{log4j_api} "
        f"--conf spark.executor.extraClassPath={log4j_core}:{log4j_api} "
        f"--conf spark.sql.adaptive.enabled=true "
        f"--conf spark.serializer=org.apache.spark.serializer.KryoSerializer "
        "pyspark-shell"
    )

    return (SparkSession.builder
            .master("local[*]")
            .appName(app_name)
            .config("spark.driver.memory", "16g")
            .config("spark.driver.userClassPathFirst", "false")
            .config("spark.executor.userClassPathFirst", "false")
            .getOrCreate())
