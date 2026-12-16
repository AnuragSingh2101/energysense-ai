#!/usr/bin/env python
"""
Model Training Script for EnergySense

Runs the complete ML pipeline:
1. Anomaly Detection (Isolation Forest)
2. Energy Forecasting (Multiple models)
3. Recommendation Generation
"""

import sys
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.anomaly_detection import run_anomaly_detection
from src.forecasting import run_forecasting
from src.recommendations import run_recommendations
from src.database import DatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_anomaly_results_to_db():
    """Load anomaly results into database."""
    anomaly_path = Path("data/processed/anomaly_results.parquet")
    if not anomaly_path.exists():
        logger.warning("Anomaly results not found, skipping DB load")
        return
    
    df = pd.read_parquet(anomaly_path)
    db = DatabaseManager()
    n = db.insert_anomaly_results(df)
    logger.info(f"Loaded {n} anomaly results into database")
    db.close()


def load_forecasts_to_db():
    """Load forecast results into database."""
    forecast_path = Path("data/processed/forecasts.parquet")
    if not forecast_path.exists():
        logger.warning("Forecast results not found, skipping DB load")
        return
    
    df = pd.read_parquet(forecast_path)
    db = DatabaseManager()
    n = db.insert_forecasts(df)
    logger.info(f"Loaded {n} forecast records into database")
    db.close()


def load_recommendations_to_db():
    """Load recommendations into database."""
    rec_path = Path("data/processed/recommendations.parquet")
    if not rec_path.exists():
        logger.warning("Recommendations not found, skipping DB load")
        return
    
    df = pd.read_parquet(rec_path)
    db = DatabaseManager()
    n = db.insert_recommendations(df)
    logger.info(f"Loaded {n} recommendations into database")
    db.close()


def main():
    """Main model training pipeline."""
    print("=" * 60)
    print("EnergySense - Model Training Pipeline")
    print("=" * 60)
    
    # Check processed data exists
    data_path = Path("data/processed/analytical_dataset.parquet")
    if not data_path.exists():
        print("❌ Processed data not found. Run prepare_data.py first.")
        sys.exit(1)
    
    # Step 1: Anomaly Detection
    print("\n🔍 Step 1: Anomaly Detection")
    print("-" * 40)
    
    try:
        anomaly_summary = run_anomaly_detection()
        print(f"✅ Anomaly detection complete")
        print(f"   Total anomalies: {anomaly_summary.get('total_anomalies', 0)}")
        print(f"   Anomaly rate: {anomaly_summary.get('anomaly_rate_pct', 0):.2f}%")
        
        # Load to database
        load_anomaly_results_to_db()
        
    except Exception as e:
        print(f"❌ Anomaly detection failed: {e}")
        logger.exception("Anomaly detection error")
    
    # Step 2: Forecasting
    print("\n🔮 Step 2: Energy Forecasting")
    print("-" * 40)
    
    try:
        forecast_results = run_forecasting()
        print(f"✅ Forecasting complete for {len(forecast_results)} buildings")
        
        for building_id, result in forecast_results.items():
            if 'error' in result:
                print(f"   ⚠️ {building_id}: {result['error']}")
            else:
                models = result.get('models', {})
                for model_name, metrics in models.items():
                    mae = metrics.get('mae', 0)
                    rmse = metrics.get('rmse', 0)
                    print(f"   {building_id} - {model_name}: MAE={mae:.2f}, RMSE={rmse:.2f}")
        
        # Load to database
        load_forecasts_to_db()
        
    except Exception as e:
        print(f"❌ Forecasting failed: {e}")
        logger.exception("Forecasting error")
    
    # Step 3: Recommendations
    print("\n💡 Step 3: Recommendation Generation")
    print("-" * 40)
    
    try:
        recommendations = run_recommendations()
        print(f"✅ Generated {len(recommendations)} recommendations")
        
        if len(recommendations) > 0:
            priority_counts = recommendations['priority'].value_counts()
            for priority, count in priority_counts.items():
                print(f"   {priority}: {count}")
        
        # Load to database
        load_recommendations_to_db()
        
    except Exception as e:
        print(f"❌ Recommendation generation failed: {e}")
        logger.exception("Recommendation error")
    
    print("\n" + "=" * 60)
    print("✅ Model Training Complete!")
    print("=" * 60)
    print("\nNext step:")
    print("  Launch dashboard: streamlit run dashboard/app.py")


# Need pandas for loading parquet files
import pandas as pd

if __name__ == "__main__":
    main()