"""
Data Preprocessing Module for EnergySense

Handles cleaning, transformation, and feature engineering of building energy data.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
import numpy as np
import yaml

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Preprocesses building energy data for analysis."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize preprocessor with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.preprocessing_config = self.config['preprocessing']
        self.dataset_config = self.config['dataset']
        
        self.timestamp_col = self.preprocessing_config['timestamp_column']
        self.building_id_col = self.preprocessing_config['building_id_column']
        self.consumption_col = self.preprocessing_config['consumption_column']
        self.temperature_col = self.preprocessing_config['temperature_column']

    def load_sample_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load sampled data from parquet files."""
        sample_dir = Path("data/sample")
        
        electricity_df = pd.read_parquet(sample_dir / "electricity_sample.parquet")
        metadata_df = pd.read_parquet(sample_dir / "metadata_sample.parquet")
        weather_df = pd.read_parquet(sample_dir / "weather_sample.parquet")
        
        logger.info(f"Loaded sample data - Electricity: {electricity_df.shape}, "
                    f"Metadata: {metadata_df.shape}, Weather: {weather_df.shape}")
        
        return electricity_df, metadata_df, weather_df

    def validate_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and parse timestamp column."""
        df = df.copy()
        
        if self.timestamp_col not in df.columns:
            raise ValueError(f"Timestamp column '{self.timestamp_col}' not found")
        
        # Convert to datetime
        df[self.timestamp_col] = pd.to_datetime(df[self.timestamp_col], errors='coerce')
        
        # Check for invalid timestamps
        invalid_count = df[self.timestamp_col].isna().sum()
        if invalid_count > 0:
            logger.warning(f"Found {invalid_count} invalid timestamps, dropping them")
            df = df.dropna(subset=[self.timestamp_col])
        
        # Sort by timestamp
        df = df.sort_values(self.timestamp_col).reset_index(drop=True)
        
        # Validate hourly frequency if configured
        if self.preprocessing_config['validate_hourly_frequency']:
            self._validate_hourly_frequency(df)
        
        return df

    def _validate_hourly_frequency(self, df: pd.DataFrame) -> None:
        """Check if timestamps are at hourly frequency."""
        if len(df) < 2:
            return
        
        diffs = df[self.timestamp_col].diff().dropna()
        expected_diff = pd.Timedelta(hours=1)
        
        # Check if most differences are 1 hour
        hourly_count = (diffs == expected_diff).sum()
        total_count = len(diffs)
        hourly_pct = hourly_count / total_count * 100
        
        logger.info(f"Hourly frequency compliance: {hourly_pct:.1f}%")
        
        if hourly_pct < 90:
            logger.warning("Data may not be strictly hourly. Check for gaps or irregular intervals.")

    def handle_missing_values(self, df: pd.DataFrame, 
                              value_columns: List[str]) -> pd.DataFrame:
        """Handle missing values in consumption data."""
        df = df.copy()
        strategy = self.preprocessing_config['missing_value_strategy']
        max_gap = self.preprocessing_config['max_interpolation_gap']
        
        for col in value_columns:
            if col not in df.columns:
                continue
            
            missing_before = df[col].isna().sum()
            
            if strategy == 'interpolate':
                # Time-based interpolation when DatetimeIndex is present, else linear
                interp_method = 'time' if isinstance(df.index, pd.DatetimeIndex) else 'linear'
                df[col] = df[col].interpolate(method=interp_method, limit=max_gap, limit_direction='both')
            elif strategy == 'forward_fill':
                df[col] = df[col].ffill(limit=max_gap)
            elif strategy == 'drop':
                df = df.dropna(subset=[col])
            elif strategy == 'zero':
                df[col] = df[col].fillna(0)
            
            missing_after = df[col].isna().sum()
            logger.info(f"Column '{col}': {missing_before} -> {missing_after} missing values")
        
        return df

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate timestamps."""
        df = df.copy()
        
        if self.preprocessing_config['remove_duplicates']:
            initial_len = len(df)
            df = df.drop_duplicates(subset=[self.timestamp_col], keep='first')
            removed = initial_len - len(df)
            if removed > 0:
                logger.info(f"Removed {removed} duplicate timestamps")
        
        return df

    def detect_invalid_readings(self, df: pd.DataFrame, 
                                value_columns: List[str]) -> pd.DataFrame:
        """Detect and flag impossible or invalid readings."""
        df = df.copy()
        
        for col in value_columns:
            if col not in df.columns:
                continue
            
            # Negative consumption (impossible for electricity)
            negative_count = (df[col] < 0).sum()
            if negative_count > 0:
                logger.warning(f"Column '{col}': {negative_count} negative values found")
                # Flag but don't remove - could be data issues
                df[f'{col}_negative_flag'] = df[col] < 0
            
            # Extremely high values (potential outliers)
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            upper_bound = Q3 + 3 * IQR
            lower_bound = Q1 - 3 * IQR
            
            outlier_count = ((df[col] > upper_bound) | (df[col] < lower_bound)).sum()
            if outlier_count > 0:
                logger.info(f"Column '{col}': {outlier_count} potential outliers (IQR method)")
                df[f'{col}_outlier_flag'] = (df[col] > upper_bound) | (df[col] < lower_bound)
        
        return df

    def normalize_building_ids(self, df: pd.DataFrame, 
                               building_columns: List[str]) -> pd.DataFrame:
        """Normalize building identifiers to consistent format."""
        df = df.copy()
        
        # Building columns are already the column names in wide format
        # Just ensure they're strings
        normalized_columns = {}
        for col in building_columns:
            if col != self.timestamp_col:
                normalized_columns[col] = str(col).strip().upper()
        
        df = df.rename(columns=normalized_columns)
        logger.info(f"Normalized {len(normalized_columns)} building identifiers")
        
        return df

    def wide_to_long(self, df: pd.DataFrame, 
                     building_columns: List[str]) -> pd.DataFrame:
        """Convert wide-format meter data to long format for analysis."""
        df = df.copy()
        
        # Melt the dataframe
        long_df = df.melt(
            id_vars=[self.timestamp_col],
            value_vars=building_columns,
            var_name=self.building_id_col,
            value_name=self.consumption_col
        )
        
        # Sort for consistency
        long_df = long_df.sort_values([self.building_id_col, self.timestamp_col]).reset_index(drop=True)
        
        logger.info(f"Converted to long format: {long_df.shape}")
        return long_df

    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived time-based features."""
        df = df.copy()
        
        dt = df[self.timestamp_col].dt
        df['hour'] = dt.hour
        df['day'] = dt.day
        df['day_of_week'] = dt.dayofweek  # 0=Monday
        df['month'] = dt.month
        df['year'] = dt.year
        df['is_weekend'] = df['day_of_week'].isin([5, 6])
        df['quarter'] = dt.quarter
        
        # Cyclical encoding for hour and day of week
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        logger.info("Added time-based features")
        return df

    def add_rolling_features(self, df: pd.DataFrame, 
                             window_hours: int = 24) -> pd.DataFrame:
        """Add rolling statistical features per building."""
        df = df.copy()
        
        # Group by building and compute rolling stats
        grouped = df.groupby(self.building_id_col)[self.consumption_col]
        
        df[f'rolling_mean_{window_hours}h'] = grouped.transform(
            lambda x: x.rolling(window=window_hours, min_periods=1).mean()
        )
        df[f'rolling_std_{window_hours}h'] = grouped.transform(
            lambda x: x.rolling(window=window_hours, min_periods=1).std()
        )
        df[f'rolling_min_{window_hours}h'] = grouped.transform(
            lambda x: x.rolling(window=window_hours, min_periods=1).min()
        )
        df[f'rolling_max_{window_hours}h'] = grouped.transform(
            lambda x: x.rolling(window=window_hours, min_periods=1).max()
        )
        
        # Fill NaN values in rolling std (first window_hours-1 values)
        df[f'rolling_std_{window_hours}h'] = df[f'rolling_std_{window_hours}h'].fillna(0)
        
        logger.info(f"Added rolling features (window={window_hours}h)")
        return df

    def merge_weather_data(self, energy_df: pd.DataFrame, 
                           weather_df: pd.DataFrame) -> pd.DataFrame:
        """Merge weather data with energy data on timestamp."""
        energy_df = energy_df.copy()
        weather_df = weather_df.copy()
        
        # Validate weather timestamps
        weather_df = self.validate_timestamps(weather_df)
        
        # Check for temperature column
        temp_cols = [c for c in weather_df.columns if 'temp' in c.lower() or 'temperature' in c.lower()]
        if not temp_cols:
            logger.warning("No temperature column found in weather data")
            return energy_df
        
        temp_col = temp_cols[0]
        logger.info(f"Using temperature column: {temp_col}")
        
        # Select relevant weather columns
        weather_cols = [self.timestamp_col, temp_col]
        weather_df = weather_df[weather_cols].rename(columns={temp_col: self.temperature_col})
        
        # Merge on timestamp
        merged = pd.merge(energy_df, weather_df, on=self.timestamp_col, how='left')
        
        # Interpolate missing temperature values
        interp_method = 'time' if isinstance(merged.index, pd.DatetimeIndex) else 'linear'
        merged[self.temperature_col] = merged[self.temperature_col].interpolate(method=interp_method)
        
        logger.info(f"Merged weather data. Temperature range: "
                    f"{merged[self.temperature_col].min():.1f} - "
                    f"{merged[self.temperature_col].max():.1f}°C")
        
        return merged

    def merge_metadata(self, energy_df: pd.DataFrame, 
                       metadata_df: pd.DataFrame) -> pd.DataFrame:
        """Merge building metadata with energy data."""
        energy_df = energy_df.copy()
        metadata_df = metadata_df.copy()
        
        # Normalize building_id in metadata
        if 'building_id' in metadata_df.columns:
            metadata_df['building_id'] = metadata_df['building_id'].astype(str).str.strip().str.upper()
        
        energy_df[self.building_id_col] = energy_df[self.building_id_col].astype(str).str.strip().str.upper()
        
        # Merge
        merged = pd.merge(energy_df, metadata_df, on=self.building_id_col, how='left')
        
        logger.info(f"Merged metadata. Columns added: "
                    f"{[c for c in merged.columns if c not in energy_df.columns]}")
        
        return merged

    def create_analytical_dataset(self) -> pd.DataFrame:
        """Create the final analytical dataset with all features."""
        logger.info("Creating analytical dataset...")
        
        # Load sample data
        electricity_df, metadata_df, weather_df = self.load_sample_data()
        
        # Validate timestamps
        electricity_df = self.validate_timestamps(electricity_df)
        
        # Get building columns (excluding timestamp)
        building_columns = [c for c in electricity_df.columns if c != self.timestamp_col]
        
        # Normalize building IDs
        electricity_df = self.normalize_building_ids(electricity_df, building_columns)
        building_columns = [c for c in electricity_df.columns if c != self.timestamp_col]
        
        # Remove duplicates
        electricity_df = self.remove_duplicates(electricity_df)
        
        # Convert to long format
        long_df = self.wide_to_long(electricity_df, building_columns)
        
        # Handle missing values
        long_df = self.handle_missing_values(long_df, [self.consumption_col])
        
        # Detect invalid readings
        long_df = self.detect_invalid_readings(long_df, [self.consumption_col])
        
        # Add time features
        long_df = self.add_time_features(long_df)
        
        # Add rolling features
        long_df = self.add_rolling_features(long_df, window_hours=24)
        
        # Merge weather data
        long_df = self.merge_weather_data(long_df, weather_df)
        
        # Merge metadata
        long_df = self.merge_metadata(long_df, metadata_df)
        
        # Ensure building_type column exists
        if 'building_type' not in long_df.columns:
            # Try common alternative names
            for col in ['primary_use', 'building_use', 'type', 'category']:
                if col in long_df.columns:
                    long_df['building_type'] = long_df[col]
                    break
            else:
                long_df['building_type'] = 'Unknown'
        
        # Final sorting
        long_df = long_df.sort_values([self.building_id_col, self.timestamp_col]).reset_index(drop=True)
        
        # Data quality report
        self._generate_quality_report(long_df)
        
        logger.info(f"Analytical dataset created: {long_df.shape}")
        return long_df

    def _generate_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate data quality report."""
        report = {
            'total_records': len(df),
            'buildings': df[self.building_id_col].nunique(),
            'date_range': {
                'start': df[self.timestamp_col].min().isoformat(),
                'end': df[self.timestamp_col].max().isoformat()
            },
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'building_coverage': df.groupby(self.building_id_col).size().to_dict(),
            'consumption_stats': df[self.consumption_col].describe().to_dict(),
            'temperature_stats': df[self.temperature_col].describe().to_dict() if self.temperature_col in df.columns else {},
            'building_types': df['building_type'].value_counts().to_dict() if 'building_type' in df.columns else {}
        }
        
        # Save report
        import json
        report_path = Path("reports/data_quality_report.json")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Data quality report saved to {report_path}")
        return report

    def save_processed_data(self, df: pd.DataFrame) -> None:
        """Save processed data to parquet."""
        output_path = Path("data/processed/analytical_dataset.parquet")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(output_path, index=False)
        logger.info(f"Saved processed data to {output_path}")


def main():
    """Main function for command-line usage."""
    logging.basicConfig(level=logging.INFO)
    preprocessor = DataPreprocessor()
    df = preprocessor.create_analytical_dataset()
    preprocessor.save_processed_data(df)
    print(f"Preprocessing complete. Dataset shape: {df.shape}")


if __name__ == "__main__":
    main()