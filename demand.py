"""PySpark job: hourly taxi demand per pickup zone.

Runs on a Google Cloud Dataproc cluster or locally on a laptop (Spark local mode).

Local:
    python demand.py --input "data/yellow_tripdata_*.parquet" --output output/hourly_demand

Dataproc:
    gcloud dataproc jobs submit pyspark demand.py --cluster=<CLUSTER> --region=<REGION> \
        -- --input gs://<BUCKET>/input/ --output gs://<BUCKET>/output/hourly_demand
"""

import argparse

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Update: paths are command-line arguments instead of a hard-coded bucket name,
# so the same script runs locally and on Dataproc (and no project ID is in the code).
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Folder with the Parquet files (local or gs://)")
parser.add_argument("--output", required=True, help="Output folder (local or gs://)")
parser.add_argument("--start", default="2024-01-01", help="First day of the study period")
parser.add_argument("--end", default="2024-04-01", help="Day after the study period")
args = parser.parse_args()

spark = SparkSession.builder.appName("nyc-taxi-hourly-demand").getOrCreate()
spark.conf.set("spark.sql.session.timeZone", "UTC")   # Update: no time-zone shifts

# 1. READ - Spark reads all three Parquet files in parallel
# Update: the pickup time is cast to a regular timestamp, which keeps the
# join in step 4 working on every Spark version.
df = (spark.read.parquet(args.input)
      .withColumn("tpep_pickup_datetime", F.col("tpep_pickup_datetime").cast("timestamp")))
print("Raw rows read:", df.count())

# 2. CLEAN - same rules as the notebook
# Update: the missing-value and date-range rules were added, so the rules now
# really match the notebook.
clean = (df
    .dropna(subset=["tpep_pickup_datetime", "PULocationID"])
    .filter(F.col("trip_distance") > 0)
    .filter(F.col("trip_distance") < 100)
    .filter(F.col("fare_amount") > 0)
    .filter(F.col("fare_amount") < 500)
    .filter(F.col("PULocationID").between(1, 263))
    .filter(F.col("tpep_pickup_datetime") >= F.lit(args.start).cast("timestamp"))
    .filter(F.col("tpep_pickup_datetime") < F.lit(args.end).cast("timestamp")))
print("Rows after cleaning:", clean.count())

# 3. AGGREGATE - this is the MapReduce step, run across the cluster
hourly = (clean
    .withColumn("pickup_hour", F.date_trunc("hour", F.col("tpep_pickup_datetime")))
    .groupBy("pickup_hour", "PULocationID")
    .agg(F.count("*").alias("trip_count"),
         F.avg("fare_amount").alias("avg_fare"),
         F.avg("trip_distance").alias("avg_distance")))
print("Zone-hours with at least one trip:", hourly.count())

# 4. Update: FILL IN ZERO-DEMAND HOURS
# Every zone with at least one pickup x every hour of the study period,
# with trip_count = 0 where no trips happened (same as the notebook).
hours = spark.sql(
    f"SELECT explode(sequence(timestamp'{args.start} 00:00:00', "
    f"timestamp'{args.end} 00:00:00' - interval 1 hour, interval 1 hour)) AS pickup_hour")
zones = hourly.select("PULocationID").distinct()

full = (hours.crossJoin(zones)
        .join(hourly, ["pickup_hour", "PULocationID"], "left")
        .fillna(0, subset=["trip_count"]))
print("Complete zone x hour grid:", full.count())

# 5. WRITE - one CSV file
(full.orderBy("pickup_hour", "PULocationID")
     .coalesce(1)
     .write.mode("overwrite")
     .option("header", True)
     .csv(args.output))

print("Job finished.")
spark.stop()
