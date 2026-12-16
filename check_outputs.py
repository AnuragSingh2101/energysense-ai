#!/usr/bin/env python
import sqlite3
import os

db_path = "data/processed/energysense.db"
conn = sqlite3.connect(db_path)
c = conn.cursor()

# Check for any files in data/processed
print("Files in data/processed:")
proc_dir = "data/processed"
if os.path.exists(proc_dir):
    for f in sorted(os.listdir(proc_dir)):
        size = os.path.getsize(os.path.join(proc_dir, f))
        print(f"  {f} ({size:,} bytes)")
else:
    print("  Directory does not exist")

# Check for anomaly results parquet
anom_path = "data/processed/anomaly_results.parquet"
if os.path.exists(anom_path):
    import pandas as pd
    df = pd.read_parquet(anom_path)
    print(f"\nAnomaly results: {len(df)} rows, columns: {list(df.columns)}")
    if 'building_id' in df.columns:
        print(f"  Buildings: {df['building_id'].unique().tolist()}")
    if 'severity' in df.columns:
        print(f"  Severity counts: {df['severity'].value_counts().to_dict()}")
    if 'method' in df.columns:
        print(f"  Method counts: {df['method'].value_counts().to_dict()}")
else:
    print(f"\n{anom_path} does not exist")

# Check for anomaly events parquet
events_path = "data/processed/anomaly_events.parquet"
if os.path.exists(events_path):
    import pandas as pd
    df = pd.read_parquet(events_path)
    print(f"\nAnomaly events: {len(df)} rows, columns: {list(df.columns)}")
else:
    print(f"\n{events_path} does not exist")

# Check for forecast outputs
fcst_path = "data/processed/forecasts.parquet"
if os.path.exists(fcst_path):
    import pandas as pd
    df = pd.read_parquet(fcst_path)
    print(f"\nForecast results: {len(df)} rows, columns: {list(df.columns)[:10]}...")
else:
    print(f"\n{fcst_path} does not exist")

# Check reports
reports_dir = "reports"
if os.path.exists(reports_dir):
    print(f"\nReports directory contents:")
    for root, dirs, files in os.walk(reports_dir):
        for f in files:
            fpath = os.path.join(root, f)
            size = os.path.getsize(fpath)
            print(f"  {fpath} ({size:,} bytes)")
else:
    print(f"\nReports directory does not exist")

conn.close()