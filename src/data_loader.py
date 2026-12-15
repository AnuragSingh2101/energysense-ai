"""
Data Loader Module for EnergySense

Handles downloading, loading, and initial inspection of the BDG2 dataset.
Supports multiple data sources: Kaggle, Zenodo, GitHub, and manual download.
"""

import os
import logging
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
import yaml
from tqdm import tqdm

try:
    import kagglehub
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    logging.warning("kagglehub not available. Install with: pip install kagglehub")

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles dataset acquisition and initial loading for BDG2 dataset."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize DataLoader with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.dataset_config = self.config['dataset']
        self.preprocessing_config = self.config['preprocessing']
        
        # Paths
        self.raw_dir = Path("data/raw")
        self.processed_dir = Path("data/processed")
        self.sample_dir = Path("data/sample")
        
        # Ensure directories exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.sample_dir.mkdir(parents=True, exist_ok=True)
        
        # Expected BDG2 files (parquet or CSV)
        self.expected_files = {
            'electricity': 'electricity.parquet',
            'metadata': 'metadata.parquet',
            'weather': 'weather.parquet',
            'chilled_water': 'chilled_water.parquet',
            'steam': 'steam.parquet',
            'hot_water': 'hot_water.parquet'
        }
        self.csv_fallback_paths = {
            'electricity': Path("data/meters/raw/electricity.csv"),
            'metadata': Path("data/metadata/metadata.csv"),
            'weather': Path("data/weather/weather.csv"),
        }

    def _resolve_file(self, key: str) -> Optional[Path]:
        """Resolve a dataset file path, checking raw_dir first then CSV fallbacks."""
        filename = self.expected_files.get(key)
        if filename:
            parquet_path = self.raw_dir / filename
            if parquet_path.exists():
                return parquet_path
        csv_path = self.csv_fallback_paths.get(key)
        if csv_path and csv_path.exists():
            return csv_path
        return None

    def check_dataset_exists(self) -> Dict[str, bool]:
        """Check which dataset files exist locally."""
        exists = {}
        for key in self.expected_files:
            filepath = self._resolve_file(key)
            exists[key] = filepath is not None
            if exists[key]:
                size_mb = filepath.stat().st_size / (1024 * 1024)
                logger.info(f"Found {filepath}: {size_mb:.1f} MB")
        return exists

    def download_from_kaggle(self) -> bool:
        """Download BDG2 dataset from Kaggle."""
        if not KAGGLE_AVAILABLE:
            logger.error("kagglehub not installed. Cannot download from Kaggle.")
            return False
        
        try:
            logger.info(f"Downloading dataset from Kaggle: {self.dataset_config['kaggle_dataset']}")
            path = kagglehub.dataset_download(self.dataset_config['kaggle_dataset'])
            logger.info(f"Dataset downloaded to: {path}")
            
            # Copy files to raw directory
            source_path = Path(path)
            for file_path in source_path.rglob("*"):
                if file_path.is_file():
                    dest = self.raw_dir / file_path.name
                    shutil.copy2(file_path, dest)
                    logger.info(f"Copied {file_path.name} to {dest}")
            
            return True
        except Exception as e:
            logger.error(f"Failed to download from Kaggle: {e}")
            return False

    def download_from_zenodo(self) -> bool:
        """Download BDG2 dataset from Zenodo (manual process)."""
        logger.info("Zenodo download requires manual intervention.")
        logger.info("Visit: https://zenodo.org/records/3887306")
        logger.info("Download the dataset files and place them in data/raw/")
        return False

    def extract_archives(self) -> bool:
        """Extract any zip archives in raw directory."""
        extracted = False
        for zip_file in self.raw_dir.glob("*.zip"):
            logger.info(f"Extracting {zip_file.name}...")
            try:
                with zipfile.ZipFile(zip_file, 'r') as zf:
                    zf.extractall(self.raw_dir)
                extracted = True
                logger.info(f"Extracted {zip_file.name}")
            except Exception as e:
                logger.error(f"Failed to extract {zip_file.name}: {e}")
        return extracted

    def inspect_raw_files(self) -> Dict[str, Any]:
        """Inspect raw data files and return schema information."""
        inspection = {}
        
        for key, filename in self.expected_files.items():
            filepath = self.raw_dir / filename
            if filepath.exists():
                try:
                    if filename.endswith('.parquet'):
                        df = pd.read_parquet(filepath)
                    elif filename.endswith('.csv'):
                        df = pd.read_csv(filepath)
                    else:
                        continue
                    
                    inspection[key] = {
                        'shape': df.shape,
                        'columns': df.columns.tolist(),
                        'dtypes': df.dtypes.astype(str).to_dict(),
                        'memory_mb': df.memory_usage(deep=True).sum() / (1024 * 1024),
                        'missing_pct': (df.isnull().sum() / len(df) * 100).to_dict(),
                        'sample': df.head(3).to_dict()
                    }
                    logger.info(f"{filename}: {df.shape[0]} rows, {df.shape[1]} cols")
                except Exception as e:
                    logger.error(f"Failed to inspect {filename}: {e}")
                    inspection[key] = {'error': str(e)}
            else:
                inspection[key] = {'status': 'not_found'}
        
        return inspection

    def _read_table(self, filepath: Path) -> pd.DataFrame:
        if filepath.suffix.lower() == '.csv':
            return pd.read_csv(filepath, low_memory=False)
        return pd.read_parquet(filepath)

    def load_electricity_data(self) -> pd.DataFrame:
        """Load electricity meter readings."""
        filepath = self._resolve_file('electricity')
        if filepath is None:
            raise FileNotFoundError("Electricity data not found in data/raw or data/meters/raw/electricity.csv")
        
        logger.info(f"Loading electricity data from {filepath}")
        df = self._read_table(filepath)
        logger.info(f"Loaded electricity data: {df.shape}")
        return df

    def load_metadata(self) -> pd.DataFrame:
        """Load building metadata."""
        filepath = self._resolve_file('metadata')
        if filepath is None:
            raise FileNotFoundError("Metadata not found in data/raw or data/metadata/metadata.csv")
        
        logger.info(f"Loading metadata from {filepath}")
        df = self._read_table(filepath)
        logger.info(f"Loaded metadata: {df.shape}")
        return df

    def load_weather_data(self) -> pd.DataFrame:
        """Load weather data."""
        filepath = self._resolve_file('weather')
        if filepath is None:
            raise FileNotFoundError("Weather data not found in data/raw or data/weather/weather.csv")
        
        logger.info(f"Loading weather data from {filepath}")
        df = self._read_table(filepath)
        logger.info(f"Loaded weather data: {df.shape}")
        return df

    def load_other_meters(self, meter_type: str) -> Optional[pd.DataFrame]:
        """Load other meter types (chilled_water, steam, hot_water)."""
        if meter_type not in self.expected_files:
            logger.warning(f"Unknown meter type: {meter_type}")
            return None
        
        filepath = self.raw_dir / self.expected_files[meter_type]
        if not filepath.exists():
            logger.info(f"{meter_type} data not found at {filepath}")
            return None
        
        logger.info(f"Loading {meter_type} data from {filepath}")
        df = pd.read_parquet(filepath)
        logger.info(f"Loaded {meter_type} data: {df.shape}")
        return df

    def select_sample_buildings(self, electricity_df: pd.DataFrame, 
                                metadata_df: pd.DataFrame) -> List[str]:
        """Select a sample of buildings for analysis."""
        np.random.seed(self.dataset_config['random_seed'])
        
        # Get buildings that have electricity data
        building_cols = [c for c in electricity_df.columns if c != 'timestamp']
        buildings_with_data = building_cols
        
        # Merge with metadata to get building types
        if 'building_id' in metadata_df.columns:
            meta_buildings = metadata_df['building_id'].tolist()
            common_buildings = [b for b in buildings_with_data if b in meta_buildings]
        else:
            common_buildings = buildings_with_data
        
        # Sample buildings
        n_sample = min(self.dataset_config['sample_buildings'], len(common_buildings))
        sampled = np.random.choice(common_buildings, size=n_sample, replace=False).tolist()
        
        logger.info(f"Selected {len(sampled)} buildings: {sampled}")
        return sampled

    def save_sample_data(self, electricity_df: pd.DataFrame, 
                         metadata_df: pd.DataFrame,
                         weather_df: pd.DataFrame,
                         building_ids: List[str]) -> None:
        """Save sampled data to sample directory."""
        # Filter electricity data
        cols = ['timestamp'] + building_ids
        sample_electricity = electricity_df[cols].copy()
        
        # Filter metadata
        sample_metadata = metadata_df[metadata_df['building_id'].isin(building_ids)].copy()
        
        # Save to parquet
        sample_electricity.to_parquet(self.sample_dir / "electricity_sample.parquet", index=False)
        sample_metadata.to_parquet(self.sample_dir / "metadata_sample.parquet", index=False)
        weather_df.to_parquet(self.sample_dir / "weather_sample.parquet", index=False)
        
        logger.info(f"Saved sample data to {self.sample_dir}")

    def run_full_ingestion(self) -> Dict[str, Any]:
        """Run complete data ingestion pipeline."""
        logger.info("Starting data ingestion pipeline...")
        
        # Check existing files
        exists = self.check_dataset_exists()
        
        # If electricity data missing, try to download
        if not exists.get('electricity', False):
            logger.info("Electricity data not found. Attempting download...")
            if self.dataset_config['source'] == 'kaggle':
                success = self.download_from_kaggle()
                if not success:
                    logger.error("Automatic download failed. Please download manually.")
                    return {'status': 'failed', 'reason': 'download_failed'}
            elif self.dataset_config['source'] == 'zenodo':
                self.download_from_zenodo()
                return {'status': 'manual_required', 'message': 'Download from Zenodo manually'}
            
            # Re-check after download
            exists = self.check_dataset_exists()
            self.extract_archives()
            exists = self.check_dataset_exists()
        
        # Inspect files
        inspection = self.inspect_raw_files()
        
        # Load core data
        try:
            electricity_df = self.load_electricity_data()
            metadata_df = self.load_metadata()
            weather_df = self.load_weather_data()
        except FileNotFoundError as e:
            logger.error(f"Required data file missing: {e}")
            return {'status': 'failed', 'reason': str(e)}
        
        # Select sample buildings
        building_ids = self.select_sample_buildings(electricity_df, metadata_df)
        
        # Save sample
        self.save_sample_data(electricity_df, metadata_df, weather_df, building_ids)
        
        return {
            'status': 'success',
            'buildings_selected': building_ids,
            'inspection': inspection
        }


def main():
    """Main function for command-line usage."""
    logging.basicConfig(level=logging.INFO)
    loader = DataLoader()
    result = loader.run_full_ingestion()
    print(result)


if __name__ == "__main__":
    main()