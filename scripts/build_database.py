#!/usr/bin/env python
"""
Phase 2: Build SQLite Analytics Database for EnergySense AI

Builds or refreshes the SQLite database from the processed CSV files.
Handles duplicate records safely and preserves timestamps and missing values.
"""

import sqlite3
import pandas as pd
from pathlib import Path
import yaml
import os

# Load configuration
with open('config/settings.yaml', 'r') as f:
    config = yaml.safe_load(f)


def get_db_path() -> Path:
    """Get the database path from config or default."""
    db_config = config['database']
    db_path = Path(db_config['path'])
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def create_tables(conn: sqlite3.Connection):
    """Create all required tables in the SQLite database."""
    cursor = conn.cursor()
    
    # Drop tables if they exist (for refresh scenario)
    cursor.execute('DROP TABLE IF EXISTS energy_readings')
    cursor.execute('DROP TABLE IF EXISTS building_metadata')
    cursor.execute('DROP TABLE IF EXISTS weather_readings')
    
    # Energy readings table
    cursor.execute('''
        CREATE TABLE energy_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            building_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            electricity_consumption REAL,
            FOREIGN KEY (building_id) REFERENCES building_metadata(building_id)
        )
    ''')
    
    # Building metadata table
    cursor.execute('''
        CREATE TABLE building_metadata (
            building_id TEXT PRIMARY KEY,
            site_id TEXT,
            primaryspaceusage TEXT,
            sub_primaryspaceusage TEXT,
            sqm REAL,
            sqft REAL,
            lat REAL,
            lng REAL,
            timezone TEXT,
            yearbuilt REAL,
            numberoffloors REAL,
            occupants REAL,
            energystarscore REAL,
            eui REAL,
            site_eui REAL,
            source_eui REAL,
            leed_level TEXT,
            rating TEXT
        )
    ''')
    
    # Weather readings table
    cursor.execute('''
        CREATE TABLE weather_readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            site_id TEXT,
            airTemperature REAL,
            cloudCoverage REAL,
            dewTemperature REAL,
            precipDepth1HR REAL,
            precipDepth6HR REAL,
            seaLvlPressure REAL,
            windDirection REAL,
            windSpeed REAL
        )
    ''')
    
    # Create indexes for performance
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_energy_building ON energy_readings(building_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_energy_timestamp ON energy_readings(timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_weather_timestamp ON weather_readings(timestamp)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_weather_site ON weather_readings(site_id)')
    cursor.execute('CREATE INDEX IF NOT EXISTS idx_building_site ON building_metadata(site_id)')
    
    conn.commit()


def load_energy_readings(conn: sqlite3.Connection, filepath: Path):
    """Load energy readings CSV into the database."""
    df = pd.read_csv(filepath)
    # Convert timestamp to string for SQLite consistency
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
    df['electricity_consumption'] = df['electricity_consumption'].astype(float)
    
    # Remove duplicates based on (building_id, timestamp)
    initial_len = len(df)
    df = df.drop_duplicates(subset=['building_id', 'timestamp'], keep='first')
    removed = initial_len - len(df)
    
    # Insert in batches
    df.to_sql('energy_readings', conn, if_exists='append', index=False, chunksize=10000)
    
    return initial_len, len(df), removed


def load_building_metadata(conn: sqlite3.Connection, filepath: Path):
    """Load building metadata CSV into the database."""
    df = pd.read_csv(filepath)
    
    # Remove duplicates based on building_id
    initial_len = len(df)
    df = df.drop_duplicates(subset=['building_id'], keep='first')
    removed = initial_len - len(df)
    
    # Ensure building_id is string
    df['building_id'] = df['building_id'].astype(str)
    
    # Use 'replace' to handle existing table from Phase 1
    df.to_sql('building_metadata', conn, if_exists='replace', index=False, chunksize=100)
    
    return initial_len, len(df), removed


def load_weather_readings(conn: sqlite3.Connection, filepath: Path):
    """Load weather readings CSV into the database."""
    df = pd.read_csv(filepath)
    # Convert timestamp to string
    df['timestamp'] = pd.to_datetime(df['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
    df['airTemperature'] = df['airTemperature'].astype(float)
    df['cloudCoverage'] = df['cloudCoverage'].astype(float)
    df['dewTemperature'] = df['dewTemperature'].astype(float)
    df['precipDepth1HR'] = df['precipDepth1HR'].astype(float)
    df['precipDepth6HR'] = df['precipDepth6HR'].astype(float)
    df['seaLvlPressure'] = df['seaLvlPressure'].astype(float)
    df['windDirection'] = df['windDirection'].astype(float)
    df['windSpeed'] = df['windSpeed'].astype(float)
    
    # Remove duplicates based on (timestamp, site_id)
    initial_len = len(df)
    df = df.drop_duplicates(subset=['timestamp', 'site_id'], keep='first')
    removed = initial_len - len(df)
    
    # Insert in batches
    df.to_sql('weather_readings', conn, if_exists='append', index=False, chunksize=10000)
    
    return initial_len, len(df), removed


def build_database(refresh: bool = False):
    """
    Build or refresh the SQLite database from processed CSV files.
    
    Args:
        refresh: If True, drops existing tables and rebuilds from scratch.
    """
    db_path = get_db_path()
    
    if db_path.exists() and not refresh:
        print(f"Database already exists at {db_path}. Use refresh=True to rebuild.")
        # Still verify tables exist
        conn = sqlite3.connect(db_path)
        tables = [table[0] for table in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        conn.close()
        return str(db_path)
    
    if db_path.exists() and refresh:
        db_path.unlink()
    
    print(f"Building database at: {db_path}")
    conn = sqlite3.connect(db_path)
    
    try:
        create_tables(conn)
        
        # Load data from processed CSVs
        data_dir = Path('data/processed')
        
        print("\nLoading energy readings...")
        init_len, final_len, removed = load_energy_readings(
            conn, data_dir / 'energy_readings.csv'
        )
        print(f"  Initial records: {init_len:,}")
        print(f"  After dedup: {final_len:,}")
        print(f"  Duplicates removed: {removed:,}")
        
        print("\nLoading building metadata...")
        init_len, final_len, removed = load_building_metadata(
            conn, data_dir / 'building_metadata.csv'
        )
        print(f"  Initial records: {init_len:,}")
        print(f"  After dedup: {final_len:,}")
        print(f"  Duplicates removed: {removed:,}")
        
        print("\nLoading weather readings...")
        init_len, final_len, removed = load_weather_readings(
            conn, data_dir / 'weather_readings.csv'
        )
        print(f"  Initial records: {init_len:,}")
        print(f"  After dedup: {final_len:,}")
        print(f"  Duplicates removed: {removed:,}")
        
        # Verify table row counts
        cursor = conn.cursor()
        print("\n--- Database Verification ---")
        for table in ['energy_readings', 'building_metadata', 'weather_readings']:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            count = cursor.fetchone()[0]
            print(f"  {table}: {count:,} rows")
        
        conn.commit()
        print("\nDatabase build complete!")
        
    except Exception as e:
        conn.rollback()
        print(f"\nError building database: {e}")
        raise
    finally:
        conn.close()
    
    return str(db_path)


def main():
    """Main entry point for the script."""
    import sys
    
    refresh = '--refresh' in sys.argv
    
    print("=" * 60)
    print("ENERGYSENSE - PHASE 2: BUILD SQLITE DATABASE")
    print("=" * 60)
    print()
    
    db_path = build_database(refresh=refresh)
    
    print()
    print(f"Database location: {db_path}")
    print()
    print("Usage:")
    print("  python scripts/build_database.py       # Build if not exists")
    print("  python scripts/build_database.py --refresh  # Rebuild from scratch")
    print()
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())