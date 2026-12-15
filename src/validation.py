"""
Data Validation Module for EnergySense

Provides comprehensive validation checks for data quality assurance.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
import yaml

logger = logging.getLogger(__name__)


class DataValidator:
    """Validates data quality at various stages of the pipeline."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize validator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.preprocessing_config = self.config['preprocessing']
        self.timestamp_col = self.preprocessing_config['timestamp_column']
        self.building_id_col = self.preprocessing_config['building_id_column']
        self.consumption_col = self.preprocessing_config['consumption_column']
        self.temperature_col = self.preprocessing_config['temperature_column']

    def validate_raw_electricity(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate raw electricity data (wide format)."""
        results = {
            'passed': True,
            'checks': {},
            'warnings': [],
            'errors': []
        }
        
        # Check 1: Required columns
        if self.timestamp_col not in df.columns:
            results['errors'].append(f"Missing required column: {self.timestamp_col}")
            results['passed'] = False
        else:
            results['checks']['timestamp_column'] = 'present'
        
        # Check 2: Data not empty
        if len(df) == 0:
            results['errors'].append("DataFrame is empty")
            results['passed'] = False
        else:
            results['checks']['non_empty'] = True
            results['checks']['row_count'] = len(df)
        
        # Check 3: Timestamp parsing
        try:
            parsed = pd.to_datetime(df[self.timestamp_col], errors='coerce')
            invalid_pct = parsed.isna().mean() * 100
            results['checks']['timestamp_parse_rate'] = 100 - invalid_pct
            if invalid_pct > 5:
                results['warnings'].append(f"{invalid_pct:.1f}% timestamps failed to parse")
        except Exception as e:
            results['errors'].append(f"Timestamp parsing failed: {e}")
            results['passed'] = False
        
        # Check 4: Building columns (numeric)
        building_cols = [c for c in df.columns if c != self.timestamp_col]
        results['checks']['building_count'] = len(building_cols)
        
        non_numeric = []
        for col in building_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric.append(col)
        if non_numeric:
            results['warnings'].append(f"Non-numeric building columns: {non_numeric}")
        
        # Check 5: Missing values
        missing_pct = df[building_cols].isnull().mean().mean() * 100
        results['checks']['overall_missing_pct'] = missing_pct
        if missing_pct > 20:
            results['warnings'].append(f"High missing data rate: {missing_pct:.1f}%")
        
        # Check 6: Negative values (impossible for electricity)
        negative_counts = {}
        for col in building_cols:
            neg_count = (df[col] < 0).sum()
            if neg_count > 0:
                negative_counts[col] = int(neg_count)
        if negative_counts:
            results['warnings'].append(f"Negative values found: {negative_counts}")
        
        return results

    def validate_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate building metadata."""
        results = {
            'passed': True,
            'checks': {},
            'warnings': [],
            'errors': []
        }
        
        # Check required columns
        required_cols = ['building_id']
        for col in required_cols:
            if col not in df.columns:
                results['errors'].append(f"Missing required column: {col}")
                results['passed'] = False
        
        if not results['passed']:
            return results
        
        # Check for duplicates
        dup_count = df['building_id'].duplicated().sum()
        if dup_count > 0:
            results['warnings'].append(f"Duplicate building_ids: {dup_count}")
        
        # Check coverage
        results['checks']['building_count'] = len(df)
        results['checks']['columns'] = df.columns.tolist()
        
        # Check for building_type or equivalent
        type_cols = ['building_type', 'primary_use', 'building_use', 'type', 'category']
        found_type = None
        for col in type_cols:
            if col in df.columns:
                found_type = col
                break
        
        if found_type:
            results['checks']['building_type_column'] = found_type
            results['checks']['building_types'] = df[found_type].value_counts().to_dict()
        else:
            results['warnings'].append("No building type column found")
        
        return results

    def validate_weather(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate weather data."""
        results = {
            'passed': True,
            'checks': {},
            'warnings': [],
            'errors': []
        }
        
        if self.timestamp_col not in df.columns:
            results['errors'].append(f"Missing timestamp column: {self.timestamp_col}")
            results['passed'] = False
            return results
        
        # Check for temperature column
        temp_cols = [c for c in df.columns if 'temp' in c.lower() or 'temperature' in c.lower()]
        if not temp_cols:
            results['warnings'].append("No temperature column found")
        else:
            results['checks']['temperature_columns'] = temp_cols
            temp_col = temp_cols[0]
            temp_stats = df[temp_col].describe()
            results['checks']['temperature_stats'] = temp_stats.to_dict()
            
            # Check for reasonable temperature range
            if temp_stats['min'] < -50 or temp_stats['max'] > 60:
                results['warnings'].append("Temperature values outside reasonable range")
        
        # Check timestamp continuity
        df_sorted = df.sort_values(self.timestamp_col)
        diffs = df_sorted[self.timestamp_col].diff().dropna()
        expected = pd.Timedelta(hours=1)
        hourly_pct = (diffs == expected).mean() * 100
        results['checks']['hourly_frequency_pct'] = hourly_pct
        
        return results

    def validate_processed_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate the final processed analytical dataset."""
        results = {
            'passed': True,
            'checks': {},
            'warnings': [],
            'errors': []
        }
        
        # Required columns
        required = [self.timestamp_col, self.building_id_col, self.consumption_col]
        for col in required:
            if col not in df.columns:
                results['errors'].append(f"Missing required column: {col}")
                results['passed'] = False
        
        if not results['passed']:
            return results
        
        # Check 1: No duplicate (building, timestamp) pairs
        dup_count = df.duplicated(subset=[self.building_id_col, self.timestamp_col]).sum()
        if dup_count > 0:
            results['errors'].append(f"Duplicate (building, timestamp) pairs: {dup_count}")
            results['passed'] = False
        else:
            results['checks']['no_duplicates'] = True
        
        # Check 2: Consumption data quality
        cons = df[self.consumption_col]
        results['checks']['consumption_stats'] = cons.describe().to_dict()
        results['checks']['consumption_missing_pct'] = cons.isnull().mean() * 100
        
        if cons.isnull().any():
            results['warnings'].append("Consumption column has missing values")
        
        # Check 3: Negative consumption
        neg_count = (cons < 0).sum()
        if neg_count > 0:
            results['warnings'].append(f"Negative consumption values: {neg_count}")
        
        # Check 4: Time features present
        time_features = ['hour', 'day_of_week', 'month', 'year', 'is_weekend']
        for feat in time_features:
            if feat in df.columns:
                results['checks'][f'has_{feat}'] = True
            else:
                results['warnings'].append(f"Missing time feature: {feat}")
        
        # Check 5: Rolling features
        rolling_features = [c for c in df.columns if c.startswith('rolling_')]
        results['checks']['rolling_features'] = rolling_features
        
        # Check 6: Weather merge
        if self.temperature_col in df.columns:
            temp = df[self.temperature_col]
            results['checks']['temperature_missing_pct'] = temp.isnull().mean() * 100
            results['checks']['temperature_stats'] = temp.describe().to_dict()
        else:
            results['warnings'].append("Temperature column not present")
        
        # Check 7: Metadata merge
        if 'building_type' in df.columns:
            results['checks']['building_types'] = df['building_type'].value_counts().to_dict()
        else:
            results['warnings'].append("Building type not present")
        
        # Check 8: Building coverage
        building_counts = df.groupby(self.building_id_col).size()
        results['checks']['buildings'] = len(building_counts)
        results['checks']['min_records_per_building'] = int(building_counts.min())
        results['checks']['max_records_per_building'] = int(building_counts.max())
        results['checks']['median_records_per_building'] = int(building_counts.median())
        
        low_coverage = building_counts[building_counts < 1000]
        if len(low_coverage) > 0:
            results['warnings'].append(f"Buildings with <1000 records: {low_coverage.to_dict()}")
        
        # Check 9: Date range
        ts_col = pd.to_datetime(df[self.timestamp_col])
        results['checks']['date_range'] = {
            'start': ts_col.min().isoformat(),
            'end': ts_col.max().isoformat(),
            'days': (ts_col.max() - ts_col.min()).days
        }
        
        return results

    def validate_anomaly_results(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate anomaly detection results."""
        results = {
            'passed': True,
            'checks': {},
            'warnings': [],
            'errors': []
        }
        
        required = ['anomaly_score', 'is_anomaly']
        for col in required:
            if col not in df.columns:
                results['errors'].append(f"Missing required column: {col}")
                results['passed'] = False
        
        if not results['passed']:
            return results
        
        # Check anomaly score range
        scores = df['anomaly_score']
        results['checks']['anomaly_score_range'] = [float(scores.min()), float(scores.max())]
        
        # Check anomaly flags
        anomaly_count = df['is_anomaly'].sum()
        anomaly_pct = anomaly_count / len(df) * 100
        results['checks']['anomaly_count'] = int(anomaly_count)
        results['checks']['anomaly_percentage'] = anomaly_pct
        
        if anomaly_pct > 10:
            results['warnings'].append(f"High anomaly rate: {anomaly_pct:.1f}%")
        
        return results

    def validate_forecast_results(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate forecasting results."""
        results = {
            'passed': True,
            'checks': {},
            'warnings': [],
            'errors': []
        }
        
        required = ['actual', 'predicted']
        for col in required:
            if col not in df.columns:
                results['errors'].append(f"Missing required column: {col}")
                results['passed'] = False
        
        if not results['passed']:
            return results
        
        # Calculate metrics
        actual = df['actual'].dropna()
        predicted = df['predicted'].dropna()
        
        # Align
        common_idx = actual.index.intersection(predicted.index)
        actual = actual.loc[common_idx]
        predicted = predicted.loc[common_idx]
        
        if len(actual) == 0:
            results['errors'].append("No overlapping actual/predicted values")
            results['passed'] = False
            return results
        
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        mape = np.mean(np.abs((actual - predicted) / actual.replace(0, np.nan))) * 100
        
        results['checks']['mae'] = float(mae)
        results['checks']['rmse'] = float(rmse)
        results['checks']['mape'] = float(mape) if not np.isnan(mape) else None
        results['checks']['sample_count'] = len(actual)
        
        return results

    def run_all_validations(self) -> Dict[str, Any]:
        """Run all validation checks on the pipeline."""
        logger.info("Running all validation checks...")
        
        all_results = {}
        
        # Load and validate raw data
        try:
            loader_config = self.config['dataset']
            raw_dir = Path("data/raw")
            
            # Check if sample data exists
            sample_dir = Path("data/sample")
            if (sample_dir / "electricity_sample.parquet").exists():
                electricity_df = pd.read_parquet(sample_dir / "electricity_sample.parquet")
                all_results['raw_electricity'] = self.validate_raw_electricity(electricity_df)
            
            if (sample_dir / "metadata_sample.parquet").exists():
                metadata_df = pd.read_parquet(sample_dir / "metadata_sample.parquet")
                all_results['metadata'] = self.validate_metadata(metadata_df)
            
            if (sample_dir / "weather_sample.parquet").exists():
                weather_df = pd.read_parquet(sample_dir / "weather_sample.parquet")
                all_results['weather'] = self.validate_weather(weather_df)
            
            # Validate processed data
            processed_path = Path("data/processed/analytical_dataset.parquet")
            if processed_path.exists():
                processed_df = pd.read_parquet(processed_path)
                all_results['processed'] = self.validate_processed_data(processed_df)
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            all_results['error'] = str(e)
        
        # Summary
        all_passed = all(r.get('passed', False) for r in all_results.values() if isinstance(r, dict))
        all_results['summary'] = {
            'all_passed': all_passed,
            'total_checks': len([k for k in all_results.keys() if k != 'summary']),
            'failed_checks': [k for k, v in all_results.items() 
                            if isinstance(v, dict) and not v.get('passed', True)]
        }
        
        return all_results


def main():
    """Main function for command-line usage."""
    logging.basicConfig(level=logging.INFO)
    validator = DataValidator()
    results = validator.run_all_validations()
    
    import json
    print(json.dumps(results, indent=2, default=str))
    
    if results.get('summary', {}).get('all_passed', False):
        print("\n✓ All validations passed!")
    else:
        print("\n✗ Some validations failed. Check warnings and errors above.")


if __name__ == "__main__":
    main()