"""Check that the PySpark job and the notebook produce the same hourly demand table.

Usage:
    python compare_outputs.py --notebook hourly_demand_local.csv --spark output/hourly_demand
"""

import argparse
import glob

import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("--notebook", default="hourly_demand_local.csv")
parser.add_argument("--spark", default="output/hourly_demand", help="Folder written by demand.py")
args = parser.parse_args()

local = pd.read_csv(args.notebook, parse_dates=["pickup_hour"])
spark = pd.concat(pd.read_csv(f, parse_dates=["pickup_hour"])
                  for f in glob.glob(f"{args.spark}/*.csv"))
# Spark writes timestamps with a "Z" (UTC) suffix; the notebook writes plain local times
# with the same values, so the time-zone label is dropped before comparing.
if spark["pickup_hour"].dt.tz is not None:
    spark["pickup_hour"] = spark["pickup_hour"].dt.tz_localize(None)

merged = local.merge(spark, on=["pickup_hour", "PULocationID"], how="outer",
                     suffixes=("_notebook", "_spark"), indicator=True)
missing = (merged["_merge"] != "both").sum()
both = merged[merged["_merge"] == "both"]
different = (both["trip_count_notebook"] != both["trip_count_spark"]).sum()

print(f"Notebook rows: {len(local):,}   Spark rows: {len(spark):,}")
print(f"Rows found in only one output: {missing:,}")
print(f"Rows with a different trip_count: {different:,}")
print("MATCH" if missing == 0 and different == 0 else "DIFFERENCES FOUND")
