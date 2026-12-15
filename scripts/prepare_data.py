#!/usr/bin/env python
"""
Data Preparation Script for EnergySense

Runs the complete data preprocessing pipeline:
1. Loads raw data
2. Cleans and validates
3. Creates analytical dataset
4. Initializes database
5. Loads data into database
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor
from src.validation import DataValidator
from src.database import DatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main data preparation pipeline."""
    print("=" * 60)
    print("EnergySense - Data Preparation Pipeline")
    print("=" * 60)
    
    # Step 1: Data Ingestion
    print("\n📥 Step 1: Data Ingestion")
    print("-" * 40)
    
    loader = DataLoader()
    ingestion_result = loader.run_full_ingestion()
    
    if ingestion_result['status'] != 'success':
        print(f"❌ Ingestion failed: {ingestion_result.get('reason', 'Unknown')}")
        if ingestion_result.get('status') == 'manual_required':
            print(ingestion_result.get('message', ''))
        sys.exit(1)
    
    print(f"✅ Selected buildings: {ingestion_result['buildings_selected']}")
    
    # Step 2: Preprocessing
    print("\n🔧 Step 2: Data Preprocessing")
    print("-" * 40)
    
    preprocessor = DataPreprocessor()
    analytical_df = preprocessor.create_analytical_dataset()
    preprocessor.save_processed_data(analytical_df)
    
    print(f"✅ Analytical dataset created: {analytical_df.shape}")
    print(f"   Buildings: {analytical_df[preprocessor.building_id_col].nunique()}")
    print(f"   Date range: {analytical_df[preprocessor.timestamp_col].min()} to {analytical_df[preprocessor.timestamp_col].max()}")
    print(f"   Features: {len(analytical_df.columns)} columns")
    
    # Step 3: Validation
    print("\n✅ Step 3: Data Validation")
    print("-" * 40)
    
    validator = DataValidator()
    validation_results = validator.run_all_validations()
    
    summary = validation_results.get('summary', {})
    print(f"Overall: {'✅ PASSED' if summary.get('all_passed') else '⚠️ ISSUES FOUND'}")
    
    for check_name, result in validation_results.items():
        if check_name == 'summary':
            continue
        if isinstance(result, dict):
            status = "✅" if result.get('passed') else "❌"
            print(f"  {status} {check_name}: {'PASSED' if result.get('passed') else 'FAILED'}")
            if result.get('warnings'):
                for warn in result['warnings']:
                    print(f"    ⚠️ {warn}")
            if result.get('errors'):
                for err in result['errors']:
                    print(f"    ❌ {err}")
    
    # Step 4: Database Initialization
    print("\n🗄️ Step 4: Database Initialization")
    print("-" * 40)
    
    db = DatabaseManager()
    db.initialize_schema()
    
    tables = db.check_tables_exist()
    for table, exists in tables.items():
        status = "✅" if exists else "❌"
        print(f"  {status} {table}")
    
    # Step 5: Load Data into Database
    print("\n📊 Step 5: Loading Data into Database")
    print("-" * 40)
    
    # Load buildings
    sample_dir = Path("data/sample")
    if (sample_dir / "metadata_sample.parquet").exists():
        metadata_df = pd.read_parquet(sample_dir / "metadata_sample.parquet")
        # Normalize building_id
        if 'building_id' in metadata_df.columns:
            metadata_df['building_id'] = metadata_df['building_id'].astype(str).str.strip().str.upper()
        n_buildings = db.insert_buildings(metadata_df)
        print(f"  ✅ Buildings: {n_buildings} inserted")
    
    # Load energy readings
    n_readings = db.insert_energy_readings(analytical_df)
    print(f"  ✅ Energy readings: {n_readings:,} inserted")
    
    # Load weather
    if (sample_dir / "weather_sample.parquet").exists():
        weather_df = pd.read_parquet(sample_dir / "weather_sample.parquet")
        n_weather = db.insert_weather_readings(weather_df)
        print(f"  ✅ Weather readings: {n_weather:,} inserted")
    
    db.close()

    # Step 6: Export processed CSV datasets
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    if (sample_dir / "metadata_sample.parquet").exists():
        meta_out = pd.read_parquet(sample_dir / "metadata_sample.parquet")
        meta_out.to_csv(processed_dir / "building_metadata.csv", index=False)
    if (sample_dir / "weather_sample.parquet").exists():
        weather_out = pd.read_parquet(sample_dir / "weather_sample.parquet")
        weather_out.to_csv(processed_dir / "weather_readings.csv", index=False)

    energy_cols = [c for c in ["timestamp", "building_id", "electricity_consumption"] if c in analytical_df.columns]
    energy_out = analytical_df[energy_cols].drop_duplicates(subset=["timestamp", "building_id"])
    energy_out.to_csv(processed_dir / "energy_readings.csv", index=False)

    combined_df = analytical_df.drop_duplicates(subset=["timestamp", "building_id"]).copy()
    if "primaryspaceusage" in combined_df.columns and "building_type" not in combined_df.columns:
        combined_df["building_type"] = combined_df["primaryspaceusage"]
    if "sqm" in combined_df.columns and "floor_area" not in combined_df.columns:
        combined_df["floor_area"] = combined_df["sqm"]
    desired_cols = [
        "timestamp", "building_id", "site_id", "electricity_consumption",
        "building_type", "floor_area", "temperature", "hour", "day", "month", "day_of_week",
    ]
    combined_out = combined_df[[c for c in desired_cols if c in combined_df.columns]]
    combined_out.to_csv(processed_dir / "energy_weather_combined.csv", index=False)
    print(f"  ✅ Exported processed CSVs to {processed_dir}")
    
    print("\n" + "=" * 60)
    print("✅ Data Preparation Complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run: python scripts/train_models.py")
    print("  2. Launch dashboard: streamlit run dashboard/app.py")


# Need pandas for metadata loading
import pandas as pd

if __name__ == "__main__":
    main()