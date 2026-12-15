"""
Analytics Module for EnergySense

Provides high-level analytical functions using the database.
"""

import logging
from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from src.database import DatabaseManager

logger = logging.getLogger(__name__)


class EnergyAnalytics:
    """High-level energy analytics using the database."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize analytics with database manager."""
        self.db = DatabaseManager(config_path)

    def get_executive_kpis(self, start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> Dict[str, Any]:
        """Get executive-level KPIs for the dashboard."""
        kpis = {}
        
        # Total consumption
        kpis['total_consumption'] = self.db.get_total_consumption(
            start_date=start_date, end_date=end_date)
        
        # Average consumption
        kpis['avg_consumption'] = self.db.get_average_consumption(
            start_date=start_date, end_date=end_date)
        
        # Peak consumption
        peak = self.db.get_peak_consumption(start_date=start_date, end_date=end_date)
        kpis['peak_consumption'] = peak.get('peak', 0)
        kpis['peak_timestamp'] = peak.get('timestamp', '')
        kpis['peak_building'] = peak.get('building_id', '')
        
        # Building count
        building_consumption = self.db.get_building_consumption(
            start_date=start_date, end_date=end_date)
        kpis['building_count'] = len(building_consumption)
        
        # Anomaly count
        quality_stats = self.db.get_data_quality_stats()
        kpis['anomaly_count'] = quality_stats.get('anomaly_count', 0)
        kpis['buildings_with_anomalies'] = quality_stats.get('buildings_with_anomalies', 0)
        
        # Consumption trend (compare first half vs second half of period)
        kpis['consumption_trend'] = self._calculate_trend(start_date, end_date)
        
        # Temperature correlation
        kpis['temp_consumption_correlation'] = self.db.get_temperature_consumption_correlation()
        
        return kpis

    def _calculate_trend(self, start_date: Optional[str], 
                         end_date: Optional[str]) -> str:
        """Calculate consumption trend direction."""
        if not start_date or not end_date:
            return "insufficient_data"
        
        # Split period in half
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        mid = start + (end - start) / 2
        
        first_half = self.db.get_total_consumption(
            start_date=start_date, end_date=mid.strftime('%Y-%m-%d'))
        second_half = self.db.get_total_consumption(
            start_date=mid.strftime('%Y-%m-%d'), end_date=end_date)
        
        if first_half == 0:
            return "insufficient_data"
        
        change_pct = (second_half - first_half) / first_half * 100
        
        if change_pct > 5:
            return "increasing"
        elif change_pct < -5:
            return "decreasing"
        else:
            return "stable"

    def get_building_rankings(self, start_date: Optional[str] = None,
                              end_date: Optional[str] = None,
                              limit: int = 10) -> pd.DataFrame:
        """Get building consumption rankings."""
        df = self.db.get_building_consumption(start_date, end_date)
        
        if df.empty:
            return df
        
        # Add rank
        df = df.copy()
        df['rank'] = range(1, len(df) + 1)
        
        # Add percentage of total
        total = df['total_consumption'].sum()
        df['pct_of_total'] = (df['total_consumption'] / total * 100).round(2)
        
        return df.head(limit)

    def get_consumption_patterns(self, building_id: Optional[str] = None,
                                 start_date: Optional[str] = None,
                                 end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
        """Get various consumption patterns for analysis."""
        patterns = {}
        
        # Hourly profile
        patterns['hourly'] = self.db.get_hourly_profile(
            building_id, start_date, end_date)
        
        # Daily trends
        patterns['daily'] = self.db.get_daily_consumption(
            building_id, start_date, end_date)
        
        # Monthly trends
        patterns['monthly'] = self.db.get_monthly_consumption(
            building_id, start_date, end_date)
        
        # Weekday vs weekend
        patterns['weekday_weekend'] = self.db.get_weekday_weekend_comparison(
            building_id, start_date, end_date)
        
        return patterns

    def get_building_comparison(self, building_ids: List[str],
                                start_date: Optional[str] = None,
                                end_date: Optional[str] = None) -> pd.DataFrame:
        """Compare multiple buildings."""
        if not building_ids:
            return pd.DataFrame()
        
        placeholders = ','.join(['?'] * len(building_ids))
        query = f"""
            SELECT 
                building_id,
                DATE(timestamp) as date,
                SUM(electricity_consumption) as daily_consumption
            FROM energy_readings
            WHERE building_id IN ({placeholders})
        """
        params = list(building_ids)
        
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " GROUP BY building_id, DATE(timestamp) ORDER BY building_id, date"
        
        return self.db.execute_query(query, tuple(params))

    def get_anomaly_analysis(self, building_id: Optional[str] = None,
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None) -> Dict[str, Any]:
        """Get anomaly analysis results."""
        query = """
            SELECT 
                ar.*,
                er.electricity_consumption as actual_consumption
            FROM anomaly_results ar
            JOIN energy_readings er 
                ON ar.building_id = er.building_id 
                AND ar.timestamp = er.timestamp
            WHERE 1=1
        """
        params = []
        
        if building_id:
            query += " AND ar.building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND ar.timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND ar.timestamp <= ?"
            params.append(end_date)
        
        query += " ORDER BY ar.timestamp"
        
        df = self.db.execute_query(query, tuple(params) if params else None)
        
        if df.empty:
            return {'anomalies': pd.DataFrame(), 'summary': {}}
        
        # Summary statistics
        anomalies = df[df['is_anomaly'] == 1]
        summary = {
            'total_anomalies': len(anomalies),
            'anomaly_rate': len(anomalies) / len(df) * 100 if len(df) > 0 else 0,
            'avg_anomaly_score': anomalies['anomaly_score'].mean() if len(anomalies) > 0 else 0,
            'max_anomaly_score': anomalies['anomaly_score'].max() if len(anomalies) > 0 else 0,
            'buildings_affected': anomalies['building_id'].nunique() if len(anomalies) > 0 else 0,
        }
        
        # Anomalies by building
        if len(anomalies) > 0:
            by_building = anomalies.groupby('building_id').agg(
                anomaly_count=('is_anomaly', 'sum'),
                avg_score=('anomaly_score', 'mean'),
                max_score=('anomaly_score', 'max')
            ).reset_index()
            summary['by_building'] = by_building.to_dict('records')
        
        return {
            'anomalies': anomalies,
            'all_results': df,
            'summary': summary
        }

    def get_forecast_analysis(self, building_id: Optional[str] = None,
                              model_name: Optional[str] = None,
                              is_future: Optional[bool] = None) -> Dict[str, Any]:
        """Get forecasting analysis results."""
        query = "SELECT * FROM forecasts WHERE 1=1"
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if model_name:
            query += " AND model_name = ?"
            params.append(model_name)
        if is_future is not None:
            query += " AND is_future = ?"
            params.append(int(is_future))
        
        query += " ORDER BY building_id, timestamp"
        
        df = self.db.execute_query(query, tuple(params) if params else None)
        
        if df.empty:
            return {'forecasts': pd.DataFrame(), 'metrics': {}}
        
        # Calculate metrics for test set (non-future)
        test_df = df[df['is_future'] == 0] if 'is_future' in df.columns else df
        
        metrics = {}
        if len(test_df) > 0 and 'actual_consumption' in test_df.columns and 'predicted_consumption' in test_df.columns:
            actual = test_df['actual_consumption'].dropna()
            predicted = test_df['predicted_consumption'].dropna()
            
            common_idx = actual.index.intersection(predicted.index)
            if len(common_idx) > 0:
                actual = actual.loc[common_idx]
                predicted = predicted.loc[common_idx]
                
                mae = np.mean(np.abs(actual - predicted))
                rmse = np.sqrt(np.mean((actual - predicted) ** 2))
                mape = np.mean(np.abs((actual - predicted) / actual.replace(0, np.nan))) * 100
                
                metrics = {
                    'mae': float(mae),
                    'rmse': float(rmse),
                    'mape': float(mape) if not np.isnan(mape) else None,
                    'sample_count': len(actual)
                }
        
        return {
            'forecasts': df,
            'metrics': metrics
        }

    def get_recommendations(self, building_id: Optional[str] = None,
                            priority: Optional[str] = None) -> pd.DataFrame:
        """Get energy efficiency recommendations."""
        query = "SELECT * FROM recommendations WHERE 1=1"
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if priority:
            query += " AND priority = ?"
            params.append(priority)
        
        query += """ ORDER BY 
            CASE priority 
                WHEN 'High' THEN 1 
                WHEN 'Medium' THEN 2 
                WHEN 'Low' THEN 3 
                ELSE 4 
            END, created_at DESC"""
        
        return self.db.execute_query(query, tuple(params) if params else None)

    def export_to_csv(self, query: str, output_path: str, 
                      params: Optional[Tuple] = None) -> bool:
        """Export query results to CSV."""
        try:
            df = self.db.execute_query(query, params)
            df.to_csv(output_path, index=False)
            logger.info(f"Exported {len(df)} rows to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return False

    def close(self):
        """Close database connection."""
        self.db.close()


def main():
    """Main function for testing."""
    logging.basicConfig(level=logging.INFO)
    analytics = EnergyAnalytics()
    
    # Test KPIs
    kpis = analytics.get_executive_kpis()
    print("KPIs:", kpis)
    
    # Test building rankings
    rankings = analytics.get_building_rankings(limit=5)
    print("Top 5 buildings:")
    print(rankings)
    
    analytics.close()


if __name__ == "__main__":
    main()