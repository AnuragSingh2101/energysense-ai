"""Phase 1: Dataset Inspection Script for EnergySense (BDG2 dataset)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_report.txt"


def find_dataset(filename: str, default_rel: str) -> Path:
    """Locate a dataset file, checking default path first then searching data/."""
    default_path = PROJECT_ROOT / default_rel
    if default_path.exists():
        return default_path
    matches = list(DATA_DIR.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Could not locate {filename} under {DATA_DIR}")
    return matches[0]


def format_size_mb(path: Path) -> str:
    return f"{path.stat().st_size / (1024 * 1024):.2f} MB"


def inspect_electricity(path: Path, out: list[str]) -> None:
    out.append("=" * 80)
    out.append(f"1. ELECTRICITY DATASET: {path.relative_to(PROJECT_ROOT)} ({format_size_mb(path)})")
    out.append("=" * 80)

    df = pd.read_csv(path, low_memory=False)
    n_rows, n_cols = df.shape
    out.append(f"Dimensions: {n_rows:,} rows x {n_cols:,} columns")

    is_wide = "timestamp" in df.columns and n_cols > 10 and "building_id" not in df.columns
    fmt = "WIDE (timestamp + 1 column per building_id)" if is_wide else "LONG"
    out.append(f"Format: {fmt}")

    building_cols = [c for c in df.columns if c != "timestamp"]
    out.append(f"Building columns count: {len(building_cols):,}")
    out.append(f"First 10 columns: {list(df.columns[:10])}")
    out.append(f"Sample dtypes (first 5): {df.dtypes.head(5).to_dict()}")

    # Timestamp analysis
    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts = int(ts.isna().sum())
    dup_ts = int(df["timestamp"].duplicated().sum())
    dup_rows = int(df.duplicated().sum())
    out.append(f"Timestamp coverage: {ts.min()} to {ts.max()}")
    out.append(f"Invalid timestamps: {invalid_ts:,}")
    out.append(f"Duplicate timestamps: {dup_ts:,}")
    out.append(f"Duplicate full rows: {dup_rows:,}")

    # Numeric readings analysis
    vals = df[building_cols].to_numpy(dtype=np.float64, copy=False)
    total_cells = vals.size
    missing_cells = int(np.isnan(vals).sum())
    missing_pct = (missing_cells / total_cells) * 100 if total_cells else 0.0
    zero_cells = int((vals == 0).sum())
    neg_cells = int((vals < 0).sum())

    out.append(f"Total meter cells: {total_cells:,}")
    out.append(f"Missing values: {missing_cells:,} ({missing_pct:.2f}%)")
    out.append(f"Zero readings: {zero_cells:,} ({(zero_cells / total_cells) * 100:.2f}%)")
    out.append(f"Negative readings: {neg_cells:,}")
    out.append("Measurement unit: kWh (BDG2 standard hourly electricity meter)")

    out.append("\nFirst 10 rows (first 5 columns):")
    out.append(df.iloc[:10, :5].to_string())
    out.append("")


def inspect_metadata(path: Path, out: list[str]) -> None:
    out.append("=" * 80)
    out.append(f"2. METADATA DATASET: {path.relative_to(PROJECT_ROOT)} ({format_size_mb(path)})")
    out.append("=" * 80)

    df = pd.read_csv(path, low_memory=False)
    n_rows, n_cols = df.shape
    out.append(f"Dimensions: {n_rows:,} rows x {n_cols:,} columns")
    out.append(f"Columns ({n_cols}): {list(df.columns)}")
    out.append(f"Unique buildings: {df['building_id'].nunique(dropna=True):,}")
    out.append(f"Unique sites: {df['site_id'].nunique(dropna=True):,}")
    out.append(f"Duplicate rows: {int(df.duplicated().sum()):,}")
    out.append(f"Duplicate building_id: {int(df['building_id'].duplicated().sum()):,}")

    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    out.append("\nMissing values by column (non-zero only):")
    for col in df.columns:
        if missing[col] > 0:
            out.append(f"  - {col}: {int(missing[col]):,} ({missing_pct[col]:.2f}%)")

    out.append("\nFirst 10 rows (first 8 columns):")
    out.append(df.iloc[:10, :8].to_string())
    out.append("")


def inspect_weather(path: Path, out: list[str]) -> None:
    out.append("=" * 80)
    out.append(f"3. WEATHER DATASET: {path.relative_to(PROJECT_ROOT)} ({format_size_mb(path)})")
    out.append("=" * 80)

    df = pd.read_csv(path, low_memory=False)
    n_rows, n_cols = df.shape
    out.append(f"Dimensions: {n_rows:,} rows x {n_cols:,} columns")
    out.append(f"Columns ({n_cols}): {list(df.columns)}")

    ts = pd.to_datetime(df["timestamp"], errors="coerce")
    out.append(f"Timestamp coverage: {ts.min()} to {ts.max()}")
    out.append(f"Invalid timestamps: {int(ts.isna().sum()):,}")
    out.append(f"Unique sites: {df['site_id'].nunique(dropna=True):,}")
    out.append(f"Duplicate rows: {int(df.duplicated().sum()):,}")
    out.append(f"Duplicate (timestamp, site_id) keys: {int(df.duplicated(subset=['timestamp', 'site_id']).sum()):,}")

    missing = df.isna().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    out.append("\nMissing values by column:")
    for col in df.columns:
        if missing[col] > 0:
            out.append(f"  - {col}: {int(missing[col]):,} ({missing_pct[col]:.2f}%)")

    out.append("\nFirst 10 rows:")
    out.append(df.head(10).to_string())
    out.append("")


def main() -> int:
    elec_path = find_dataset("electricity.csv", "data/meters/raw/electricity.csv")
    meta_path = find_dataset("metadata.csv", "data/metadata/metadata.csv")
    weather_path = find_dataset("weather.csv", "data/weather/weather.csv")

    lines: list[str] = [
        "EnergySense - Phase 1 Data Quality & Inspection Report",
        f"Project Root: {PROJECT_ROOT}",
        "",
    ]

    inspect_electricity(elec_path, lines)
    inspect_metadata(meta_path, lines)
    inspect_weather(weather_path, lines)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nReport saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
