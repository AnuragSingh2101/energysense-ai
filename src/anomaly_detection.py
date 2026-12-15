"""
Anomaly Detection Module for EnergySense

Uses Isolation Forest to detect unusual electricity consumption patterns.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import yaml

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """Detects anomalies in building energy consumption using Isolation Forest."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize anomaly detector with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.anomaly_config = self.config['anomaly_detection']
        self.preprocessing_config = self.config['preprocessing']
        
        self.building_id_col = self.preprocessing_config['building_id_column']
        self.timestamp_col = self.preprocessing_config['timestamp_column']
        self.consumption_col = self.preprocessing_config['consumption_column']
        
        self.contamination = self.anomaly_config['contamination']
        self.n_estimators = self.anomaly_config['n_estimators']
        self.random_state = self.anomaly_config['random_state']
        self.feature_cols = self.anomaly_config['features']
        self.min_readings = self.anomaly_config['min_readings_per_building']
        
        self.model = None
        self.scaler = StandardScaler()
        self.is_fitted = False

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for anomaly detection."""
        df = df.copy()
        
        # Ensure required features exist
        required_features = ['hour', 'day_of_week', 'consumption']
        for feat in required_features:
            if feat not in df.columns:
                if feat == 'consumption' and self.consumption_col in df.columns:
                    df['consumption'] = df[self.consumption_col]
                else:
                    raise ValueError(f"Required feature '{feat}' not found in data")
        
        # Add rolling features if not present
        if 'rolling_mean_24h' not in df.columns:
            df = self._add_rolling_features(df)
        
        # Select feature columns
        available_features = [c for c in self.feature_cols if c in df.columns]
        missing = [c for c in self.feature_cols if c not in df.columns]
        
        if missing:
            logger.warning(f"Missing features, will use available: {missing}")
        
        feature_df = df[available_features].copy()
        
        # Handle any remaining NaN values
        feature_df = feature_df.fillna(0)
        
        logger.info(f"Prepared features: {available_features}")
        return feature_df, available_features

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add rolling statistical features per building."""
        df = df.copy()
        
        grouped = df.groupby(self.building_id_col)[self.consumption_col]
        
        df['rolling_mean_24h'] = grouped.transform(
            lambda x: x.rolling(window=24, min_periods=1).mean()
        )
        df['rolling_std_24h'] = grouped.transform(
            lambda x: x.rolling(window=24, min_periods=1).std()
        ).fillna(0)
        
        return df

    def train(self, df: pd.DataFrame, building_id: Optional[str] = None) -> Dict[str, Any]:
        """Train Isolation Forest model on energy data."""
        logger.info("Training Isolation Forest model...")
        
        # Filter by building if specified
        if building_id:
            train_df = df[df[self.building_id_col] == building_id].copy()
            logger.info(f"Training on building: {building_id} ({len(train_df)} readings)")
        else:
            train_df = df.copy()
            logger.info(f"Training on all buildings ({len(train_df)} readings)")
        
        # Check minimum readings
        if len(train_df) < self.min_readings:
            raise ValueError(f"Insufficient data: {len(train_df)} readings, "
                           f"minimum required: {self.min_readings}")
        
        # Prepare features
        feature_df, feature_names = self.prepare_features(train_df)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(feature_df)
        
        # Train Isolation Forest
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=1  # Avoid multiprocessing issues in test environments
        )
        
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        # Get anomaly scores on training data
        scores = self.model.decision_function(X_scaled)
        predictions = self.model.predict(X_scaled)
        
        # Convert predictions: -1 = anomaly, 1 = normal
        is_anomaly = (predictions == -1).astype(int)
        
        # Add results to dataframe
        result_df = train_df.copy()
        result_df['anomaly_score'] = scores
        result_df['is_anomaly'] = is_anomaly
        
        # Training statistics
        n_anomalies = is_anomaly.sum()
        anomaly_rate = n_anomalies / len(train_df) * 100
        
        stats = {
            'building_id': building_id or 'all',
            'total_readings': len(train_df),
            'anomalies_detected': int(n_anomalies),
            'anomaly_rate_pct': round(anomaly_rate, 2),
            'contamination_param': self.contamination,
            'features_used': feature_names,
            'score_range': [float(scores.min()), float(scores.max())],
            'score_mean': float(scores.mean()),
            'score_std': float(scores.std())
        }
        
        logger.info(f"Training complete. Anomalies: {n_anomalies} ({anomaly_rate:.2f}%)")
        return stats

    def detect(self, df: pd.DataFrame, building_id: Optional[str] = None) -> pd.DataFrame:
        """Detect anomalies in new data using trained model."""
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Filter by building if specified
        if building_id:
            detect_df = df[df[self.building_id_col] == building_id].copy()
        else:
            detect_df = df.copy()
        
        if len(detect_df) == 0:
            logger.warning("No data to detect anomalies on")
            return pd.DataFrame()
        
        # Prepare features
        feature_df, feature_names = self.prepare_features(detect_df)
        
        # Scale features using fitted scaler
        X_scaled = self.scaler.transform(feature_df)
        
        # Get anomaly scores and predictions
        scores = self.model.decision_function(X_scaled)
        predictions = self.model.predict(X_scaled)
        is_anomaly = (predictions == -1).astype(int)
        
        # Create results dataframe
        result_df = detect_df[[self.building_id_col, self.timestamp_col, self.consumption_col]].copy()
        result_df['anomaly_score'] = scores
        result_df['is_anomaly'] = is_anomaly
        result_df['model_name'] = 'IsolationForest'
        result_df['model_version'] = '1.0'
        result_df['contamination'] = self.contamination
        result_df['features_used'] = json.dumps(feature_names)
        
        n_anomalies = is_anomaly.sum()
        logger.info(f"Detection complete. Anomalies: {n_anomalies} ({n_anomalies/len(detect_df)*100:.2f}%)")
        
        return result_df

    def train_and_detect(self, df: pd.DataFrame, 
                         building_id: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Train on data and detect anomalies in the same data (for initial analysis)."""
        stats = self.train(df, building_id)
        results = self.detect(df, building_id)
        return results, stats

    def save_model(self, path: str) -> None:
        """Save trained model and scaler."""
        if not self.is_fitted:
            raise ValueError("No trained model to save")
        
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_cols': self.feature_cols,
            'contamination': self.contamination,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, path)
        logger.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """Load trained model and scaler."""
        model_data = joblib.load(path)
        
        self.model = model_data['model']
        self.scaler = model_data['scaler']
        self.feature_cols = model_data['feature_cols']
        self.contamination = model_data['contamination']
        self.is_fitted = model_data['is_fitted']
        
        logger.info(f"Model loaded from {path}")

    def get_anomaly_summary(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """Generate summary of anomaly detection results."""
        if results_df.empty:
            return {}
        
        anomalies = results_df[results_df['is_anomaly'] == 1]
        
        summary = {
            'total_readings': len(results_df),
            'total_anomalies': len(anomalies),
            'anomaly_rate_pct': len(anomalies) / len(results_df) * 100,
            'avg_anomaly_score': float(results_df['anomaly_score'].mean()),
            'anomaly_score_range': [
                float(results_df['anomaly_score'].min()),
                float(results_df['anomaly_score'].max())
            ]
        }
        
        if len(anomalies) > 0:
            summary['anomaly_score_stats'] = {
                'mean': float(anomalies['anomaly_score'].mean()),
                'std': float(anomalies['anomaly_score'].std()),
                'min': float(anomalies['anomaly_score'].min()),
                'max': float(anomalies['anomaly_score'].max())
            }
            
            # Anomalies by building
            if self.building_id_col in anomalies.columns:
                by_building = anomalies.groupby(self.building_id_col).agg(
                    count=('is_anomaly', 'sum'),
                    avg_score=('anomaly_score', 'mean')
                ).reset_index()
                summary['by_building'] = by_building.to_dict('records')
            
            # Anomalies by hour
            if 'hour' in anomalies.columns:
                by_hour = anomalies.groupby('hour').size().reset_index(name='count')
                summary['by_hour'] = by_hour.to_dict('records')
            
            # Anomalies by day of week
            if 'day_of_week' in anomalies.columns:
                by_dow = anomalies.groupby('day_of_week').size().reset_index(name='count')
                summary['by_day_of_week'] = by_dow.to_dict('records')
        
        return summary


def run_anomaly_detection(config_path: str = "config/settings.yaml") -> Dict[str, Any]:
    """Run complete anomaly detection pipeline."""
    logging.basicConfig(level=logging.INFO)
    
    # Load processed data
    data_path = Path("data/processed/analytical_dataset.parquet")
    if not data_path.exists():
        raise FileNotFoundError(f"Processed data not found at {data_path}. Run preprocessing first.")
    
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded data: {df.shape}")
    
    # Initialize detector
    detector = AnomalyDetector(config_path)
    
    # Train and detect on all data
    results, stats = detector.train_and_detect(df)
    
    # Save model
    model_path = Path("models/anomaly_detector.joblib")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    detector.save_model(str(model_path))
    
    # Generate summary
    summary = detector.get_anomaly_summary(results)
    summary['training_stats'] = stats
    
    # Save results
    output_path = Path("data/processed/anomaly_results.parquet")
    results.to_parquet(output_path, index=False)
    logger.info(f"Anomaly results saved to {output_path}")
    
    # Save summary
    import json
    summary_path = Path("reports/anomaly_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    return summary


def main():
    """Main function for command-line usage."""
    summary = run_anomaly_detection()
    print("Anomaly Detection Summary:")
    import json
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()