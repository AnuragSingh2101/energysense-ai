"""
Tests for Recommendations Module
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.recommendations import RecommendationEngine


class TestRecommendations:
    """Test cases for RecommendationEngine class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n = 5000
        
        timestamps = list(pd.date_range('2016-01-01', periods=2500, freq='h')) * 2
        hours = list(range(24)) * (2500 // 24) + list(range(2500 % 24))
        hours = hours * 2
        day_of_week = [d // 24 % 7 for d in range(2500)] * 2
        
        df = pd.DataFrame({
            'building_id': ['BLDG_001'] * 2500 + ['BLDG_002'] * 2500,
            'timestamp': timestamps,
            'electricity_consumption': list(np.random.normal(100, 20, 2500)) + 
                                       list(np.random.normal(150, 30, 2500)),
            'hour': hours,
            'day_of_week': day_of_week,
            'day': [1] * 5000,
            'month': [1] * 5000,
            'year': [2016] * 5000,
            'is_weekend': [0] * 5000,
            'quarter': [1] * 5000,
            'temperature': list(np.random.normal(15, 10, 2500)) + 
                          list(np.random.normal(20, 10, 2500))
        })
        
        # Add weekend data
        df.loc[df['day_of_week'].isin([5, 6]), 'is_weekend'] = 1
        
        return df
    
    @pytest.fixture
    def anomaly_data(self):
        """Create sample anomaly data."""
        hours = list(range(24)) * 4 + list(range(4))
        return pd.DataFrame({
            'building_id': ['BLDG_001'] * 100,
            'timestamp': pd.date_range('2016-01-01', periods=100, freq='h'),
            'is_anomaly': [0] * 95 + [1] * 5,
            'anomaly_score': list(np.random.normal(0, 1, 95)) + list(np.random.normal(-2, 0.5, 5)),
            'hour': hours
        })
    
    def test_analyze_overnight_consumption(self, sample_data):
        """Test overnight consumption analysis."""
        engine = RecommendationEngine()
        recs = engine.analyze_overnight_consumption(sample_data)
        
        assert isinstance(recs, list)
        # Should not crash
    
    def test_analyze_weekend_consumption(self, sample_data):
        """Test weekend consumption analysis."""
        engine = RecommendationEngine()
        recs = engine.analyze_weekend_consumption(sample_data)
        
        assert isinstance(recs, list)
    
    def test_analyze_peak_patterns(self, sample_data):
        """Test peak pattern analysis."""
        engine = RecommendationEngine()
        recs = engine.analyze_peak_patterns(sample_data)
        
        assert isinstance(recs, list)
    
    def test_analyze_temperature_sensitivity(self, sample_data):
        """Test temperature sensitivity analysis."""
        engine = RecommendationEngine()
        recs = engine.analyze_temperature_sensitivity(sample_data)
        
        assert isinstance(recs, list)
    
    def test_analyze_anomaly_patterns(self, sample_data, anomaly_data):
        """Test anomaly pattern analysis."""
        engine = RecommendationEngine()
        recs = engine.analyze_anomaly_patterns(sample_data, anomaly_data)
        
        assert isinstance(recs, list)
    
    def test_generate_all_recommendations(self, sample_data, anomaly_data):
        """Test full recommendation generation."""
        engine = RecommendationEngine()
        rec_df = engine.generate_all_recommendations(sample_data, anomaly_data)
        
        assert isinstance(rec_df, pd.DataFrame)
        if len(rec_df) > 0:
            assert 'building_id' in rec_df.columns
            assert 'recommendation_type' in rec_df.columns
            assert 'priority' in rec_df.columns
            assert 'pattern_detected' in rec_df.columns
            assert 'confidence' in rec_df.columns
            assert all(rec_df['confidence'] >= 0)
            assert all(rec_df['confidence'] <= 1)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])