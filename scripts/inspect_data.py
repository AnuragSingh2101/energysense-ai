#!/usr/bin/env python
"""
Phase 2: Data Inspection Script for EnergySense AI

Inspects the processed CSV files from Phase 1 and generates a data quality report.
Adapts to the actual processed data schema.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

def inspect_energy_readings(filepath: Path):
    """Inspect the energy_readings.csv file."""
    df = pd.read_csv(filepath)
    results = {
        'filename': filepath.name,
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {c: str(d) for c, d in df.dtypes.items()},
        'buildings': df['building_id'].nunique(),
        'date_range': {
            'start': df['timestamp'].min(),
            'end': df['timestamp'].max()
        },
        'missing_values': int(df['electricity_consumption'].isna().sum()),
        'zero_readings': int((df['electricity_consumption'] == 0).sum()),
        'negative_readings': int((df['electricity_consumption'] < 0).sum()),
        'unique_timestamps': df['timestamp'].nunique(),
    }
    return results

def inspect_building_metadata(filepath: Path):
    """Inspect the building_metadata.csv file."""
    df = pd.read_csv(filepath)
    results = {
        'filename': filepath.name,
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {c: str(d) for c, d in df.dtypes.items()},
        'buildings': len(df),
        'site_ids': df['site_id'].nunique(),
        'primary_space_usage': df['primaryspaceusage'].value_counts().to_dict(),
        'floor_area_stats': {
            'sqm_min': float(df['sqm'].min()),
            'sqm_max': float(df['sqm'].max()),
            'sqm_mean': float(df['sqm'].mean()),
            'sqft_min': float(df['sqft'].min()),
            'sqft_max': float(df['sqft'].max()),
            'sqft_mean': float(df['sqft'].mean()),
        },
        'building_ids': list(df['building_id']),
    }
    return results

def inspect_weather_readings(filepath: Path):
    """Inspect the weather_readings.csv file."""
    df = pd.read_csv(filepath)
    results = {
        'filename': filepath.name,
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {c: str(d) for c, d in df.dtypes.items()},
        'date_range': {
            'start': df['timestamp'].min(),
            'end': df['timestamp'].max()
        },
        'sites': df['site_id'].nunique(),
        'temp_range': {
            'min': float(df['airTemperature'].min()),
            'max': float(df['airTemperature'].max())
        },
        'missing_temperature': int(df['airTemperature'].isna().sum()),
        'unique_timestamps': df['timestamp'].nunique(),
    }
    return results

def inspect_combined_dataset(filepath: Path):
    """Inspect the energy_weather_combined.csv file."""
    df = pd.read_csv(filepath)
    results = {
        'filename': filepath.name,
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': {c: str(d) for c, d in df.dtypes.items()},
        'buildings': df['building_id'].nunique(),
        'date_range': {
            'start': df['timestamp'].min(),
            'end': df['timestamp'].max()
        },
        'hour_range': {
            'min': int(df['hour'].min()),
            'max': int(df['hour'].max())
        },
        'day_range': {
            'min': int(df['day'].min()),
            'max': int(df['day'].max())
        },
        'month_range': {
            'min': int(df['month'].min()),
            'max': int(df['month'].max())
        },
        'dow_range': {
            'min': int(df['day_of_week'].min()),
            'max': int(df['day_of_week'].max())
        },
        'missing_electricity': int(df['electricity_consumption'].isna().sum()),
        'missing_temperature': int(df['temperature'].isna().sum()),
        'building_types': df['building_type'].value_counts().to_dict() if 'building_type' in df.columns else {},
    }
    return results

def generate_report(results, output_path: Path):
    """Generate a text report from inspection results."""
    lines = []
    lines.append("=" * 60)
    lines.append("ENERGYSENSE - DATA QUALITY INSPECTION REPORT")
    lines.append("=" * 60)
    lines.append("")
    
    for key, value in results.items():
        if isinstance(value, dict):
            lines.append(f"--- {key.replace('_', ' ').title()} ---")
            for k, v in value.items():
                lines.append(f"  {k}: {v}")
            lines.append("")
        else:
            lines.append(f"--- {key.replace('_', ' ').title()} ---")
            lines.append(f"  {value}")
            lines.append("")
    
    lines.append("=" * 60)
    lines.append("END OF REPORT")
    lines.append("=" * 60)
    
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

def main():
    """Main function to run all inspections."""
    base = Path('data/processed')
    
    print("=" * 60)
    print("ENERGYSENSE - PHASE 2: DATA INSPECTION")
    print("=" * 60)
    
    print("\n1. Inspecting energy_readings.csv...")
    er = inspect_energy_readings(base / 'energy_readings.csv')
    print(f"   Shape: {er['shape']}")
    print(f"   Buildings: {er['buildings']}")
    print(f"   Date range: {er['date_range']['start']} to {er['date_range']['end']}")
    print(f"   Missing values: {er['missing_values']}")
    print(f"   Zero readings: {er['zero_readings']}")
    print(f"   Negative readings: {er['negative_readings']}")
    
    print("\n2. Inspecting building_metadata.csv...")
    bm = inspect_building_metadata(base / 'building_metadata.csv')
    print(f"   Shape: {bm['shape']}")
    print(f"   Buildings: {bm['buildings']}")
    print(f"   Site IDs: {bm['site_ids']}")
    print(f"   Building IDs: {bm['building_ids']}")
    print(f"   Primary space usage: {bm['primary_space_usage']}")
    print(f"   Floor area (sqm): {bm['floor_area_stats']}")
    
    print("\n3. Inspecting weather_readings.csv...")
    wr = inspect_weather_readings(base / 'weather_readings.csv')
    print(f"   Shape: {wr['shape']}")
    print(f"   Sites: {wr['sites']}")
    print(f"   Date range: {wr['date_range']['start']} to {wr['date_range']['end']}")
    print(f"   Temperature range: {wr['temp_range']['min']:.1f} to {wr['temp_range']['max']:.1f}°C")
    print(f"   Missing temperature: {wr['missing_temperature']}")
    
    print("\n4. Inspecting energy_weather_combined.csv...")
    cw = inspect_combined_dataset(base / 'energy_weather_combined.csv')
    print(f"   Shape: {cw['shape']}")
    print(f"   Buildings: {cw['buildings']}")
    print(f"   Date range: {cw['date_range']['start']} to {cw['date_range']['end']}")
    print(f"   Hour range: {cw['hour_range']['min']} to {cw['hour_range']['max']}")
    print(f"   Day range: {cw['day_range']['min']} to {cw['day_range']['max']}")
    print(f"   Month range: {cw['month_range']['min']} to {cw['month_range']['max']}")
    print(f"   DOW range: {cw['dow_range']['min']} to {cw['dow_range']['max']}")
    print(f"   Missing electricity: {cw['missing_electricity']}")
    print(f"   Missing temperature: {cw['missing_temperature']}")
    print(f"   Building types: {cw['building_types']}")
    
    # Generate report
    print("\n5. Generating data quality report...")
    all_results = {
        'energy_readings': er,
        'building_metadata': bm,
        'weather_readings': wr,
        'energy_weather_combined': cw,
    }
    generate_report(all_results, Path('reports/data_quality_report.txt'))
    print("   Report saved to: reports/data_quality_report.txt")
    
    print("\n" + "=" * 60)
    print("INSPECTION COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()