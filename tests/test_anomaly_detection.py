"""
Tests for Anomaly Detection Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.anomaly_detection import AnomalyDetector


class TestAnomalyDetection:
    """Test cases for AnomalyDetector class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n = 1000
        
        df = pd.DataFrame({
            'building_id': ['BLDG_001'] * n,
            'timestamp': pd.date_range('2016-01-01', periods=n, freq='h'),
            'electricity_consumption': np.random.normal(100, 20, n),
            'hour': list(range(24)) * (n // 24) + list(range(n % 24)),
            'day_of_week': [d // 24 % 7 for d in range(n)],
            'day': [1] * n,
            'month': [1] * n,
            'year': [2016] * n,
            'is_weekend': [0] * n,
            'quarter': [1] * n,
            'rolling_mean_24h': np.random.normal(100, 5, n),
            'rolling_std_24h': np.abs(np.random.normal(10, 2, n)),
            'temperature': np.random.normal(15, 10, n)
        })
        
        # Add some anomalies
        df.loc[10, 'electricity_consumption'] = 500  # Spike
        df.loc[20, 'electricity_consumption'] = -50  # Negative
        
        return df
    
    def test_prepare_features(self, sample_data):
        """Test feature preparation."""
        detector = AnomalyDetector()
        features, feature_names = detector.prepare_features(sample_data)
        
        assert 'hour' in features.columns
        assert 'day_of_week' in features.columns
        assert 'consumption' in features.columns
        assert 'rolling_mean_24h' in features.columns
        assert 'rolling_std_24h' in features.columns
        assert not features.isna().any().any()
    
    def test_train_and_detect(self, sample_data):
        """Test training and detection."""
        detector = AnomalyDetector()
        results, stats = detector.train_and_detect(sample_data)
        
        assert 'anomaly_score' in results.columns
        assert 'is_anomaly' in results.columns
        assert stats['total_readings'] == len(sample_data)
        assert stats['anomalies_detected'] >= 0
        assert 0 <= stats['anomaly_rate_pct'] <= 100
    
    def test_anomaly_score_range(self, sample_data):
        """Test anomaly scores are reasonable."""
        detector = AnomalyDetector()
        results, _ = detector.train_and_detect(sample_data)
        
        scores = results['anomaly_score']
        # Scores should be negative for anomalies, positive for normal
        assert scores.min() < scores.max()
        
        anomalies = results[results['is_anomaly'] == 1]
        normal = results[results['is_anomaly'] == 0]
        
        if len(anomalies) > 0 and len(normal) > 0:
            # Anomalies should generally have lower (more negative) scores
            assert anomalies['anomaly_score'].mean() < normal['anomaly_score'].mean()
    
    def test_get_anomaly_summary(self, sample_data):
        """Test anomaly summary generation."""
        detector = AnomalyDetector()
        results, _ = detector.train_and_detect(sample_data)
        summary = detector.get_anomaly_summary(results)
        
        assert 'total_readings' in summary
        assert 'total_anomalies' in summary
        assert 'anomaly_rate_pct' in summary
        assert summary['total_readings'] == len(sample_data)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])