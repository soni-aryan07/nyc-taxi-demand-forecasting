# NYC Taxi Demand Forecasting

Forecasting **hourly taxi pickups for every NYC taxi zone** from 9.5 million Yellow Taxi trips (January–March 2024), with a pandas notebook and a PySpark job that runs locally or on **Google Cloud Dataproc**.

## Key results

Tested on March 2024 (models trained on January–February):

| Model | MAE (trips/hour) | RMSE | R² | MAE vs. baseline |
|---|---:|---:|---:|---:|
| **Historical average** (baseline) | 3.72 | 12.67 | 0.945 | – |
| Linear Regression (zone as number) | 25.98 | 52.99 | 0.035 | +598% |
| Linear Regression (one-hot) | 12.42 | 32.81 | 0.630 | +234% |
| Random Forest | 3.73 | 12.71 | 0.944 | +0.3% |
| **Random Forest + lag features** | **3.62** | **12.21** | **0.949** | **−2.7%** |

- **Taxi demand is highly regular.** A simple historical average (mean demand for each zone, weekday and hour) already explains 94.5% of the variation. A Random Forest using the same calendar information only matches it.
- **Recent demand adds a small but real improvement.** Adding demand from one day and one week earlier lowers the error by 2.7%. The gain comes mainly from the evening (20:00–22:00), when demand varies most from week to week.
- **Demand is concentrated:** Manhattan accounts for 90% of all trips, and 60% of all zone-hours have no pickups at all.

![Actual vs predicted demand](images/actual_vs_predicted.png)

## Business question

Taxi operators and dispatch systems need to know **where and when demand will be high**, so drivers can be in position before customers start waiting. The goal: predict the number of pickups in each taxi zone for every hour, using only information available a day in advance.

## Data

- **Source:** [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), Yellow Taxi, January–March 2024 (Parquet), plus the TLC taxi zone lookup.
- **Size:** 9,554,778 trips → 9,179,319 after cleaning (3.9% removed) → 565,656 zone-hours (259 zones × 2,184 hours).
- **Cleaning:** removed trips with missing pickup time or zone, distance ≤ 0 or ≥ 100 miles, fare ≤ $0 or ≥ $500, unknown zones (264/265), or pickups outside the study period.

## Approach

```
Parquet files → clean → hourly demand per zone → complete zone × hour grid → features → time-based split → models → evaluation
```

1. **Complete zone × hour grid.** A plain `groupby` only creates rows for hours that had trips. The table is expanded to every zone and every hour, with 0 where nothing happened.
2. **Features:** zone, hour of day, weekday, weekend flag, plus **lag features**: demand in the same zone 24 hours and one week earlier.
3. **Time-based split:** train on January–February, test on March. No shuffling, so the models never see the future.
4. **Baselines first:** every model is compared with the historical average and a linear model with one-hot encoded zones. A model is only useful if it beats them.

![Demand heatmap](images/demand_heatmap.png)

Demand peaks on weekday evenings (busiest slot: Thursday 18:00). At weekends the morning rise starts later and demand stays high after midnight.

![Error by hour of day](images/mae_by_hour.png)

## PySpark version

`demand.py` does the cleaning and aggregation as a PySpark job, including the zero-demand hours. The same script runs in Spark's local mode on a laptop or on a cluster with `gs://` paths.

- The original version ran on a **Google Cloud Dataproc** cluster (1 master + 2 workers) with data in Cloud Storage:

![Dataproc run](images/dataproc_run.png)

- The updated version was run locally on all three months. Its output **matches the notebook row for row** (565,656 zone-hours, identical trip counts), checked with `compare_outputs.py`.

## Improvements over the original coursework version

This project started as a university assignment. On review, I found and fixed these problems:

- **Zero-demand hours were missing.** The original table only contained zone-hours with at least one trip, so the model never saw the 60% of hours with no pickups.
- **The baseline was unfair.** The original Linear Regression treated the zone ID as a number, so the Random Forest looked impressive by comparison (R² 0.935 vs. 0.075). Compared with a historical-average baseline, calendar features alone add nothing. The lag features are what actually improve the forecast.
- **Trips filed in the wrong month.** A few trips in each monthly file belong to a neighbouring month (e.g. 19 February trips in the March file). Trips are now assigned to training or testing by their pickup time.
- **The PySpark job didn't fully match the notebook.** It lacked two cleaning rules. Both now produce identical output.

## Limitations and next steps

- No weather, public holiday or event data. These drive the spikes that calendar features cannot predict.
- Three months of data, so no yearly seasonality.
- Next: add weather and holiday features, try gradient boosting (LightGBM), and analyse errors per zone (e.g. airports vs. Midtown).

## How to run

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # creates .venv with the exact versions in uv.lock
```

1. Download the three Parquet files into `data/` (links in `data/README.md`).
2. Run the notebook: `uv run jupyter lab` and open `nyc_taxi_demand_analysis.ipynb` (about one minute on a laptop).
3. Optional, PySpark (needs Java 17):
   ```bash
   uv run python demand.py --input "data/yellow_tripdata_*.parquet" --output output/hourly_demand
   uv run python compare_outputs.py
   ```

Without uv: `pip install -r requirements.txt` in a virtual environment, then run the same commands without `uv run`.

## Project structure

```
├── nyc_taxi_demand_analysis.ipynb   # cleaning, EDA, features, models, evaluation
├── pyproject.toml                   # project dependencies
├── uv.lock                          # exact versions (uv sync installs these)
├── requirements.txt                 # same dependencies, for pip users
├── demand.py                        # PySpark job (local or Google Cloud Dataproc)
├── compare_outputs.py               # checks the Spark output against the notebook
├── data/
│   ├── README.md                    # download links (trip data is not committed)
│   └── taxi_zone_lookup.csv
├── images/                          # figures used in this README
└── docs/                            # original university report (optional)
```

## Author

**Aryan Soni** · [LinkedIn](https://www.linkedin.com/in/aryansoni7331)
