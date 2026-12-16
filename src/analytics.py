"""
Phase 2: Analytics Module for EnergySense AI

Provides reusable functions to execute analytics queries against the
SQLite database and return structured results.
"""

import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class EnergyAnalytics:
    """High-level energy analytics using the SQLite database."""

    def __init__(self, db_path: str = "data/processed/energysense.db"):
        self.db_path = db_path

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection."""
        conn = sqlite3.connect(self.db_path)
        return conn

    def get_total_consumption(self) -> Dict[str, Any]:
        """Get total electricity consumption across all selected buildings."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT 
                SUM(electricity_consumption) AS total_kwh,
                COUNT(DISTINCT building_id) AS building_count,
                COUNT(*) AS total_readings
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
        """)
        row = cursor.fetchone()
        result = {
            'total_kwh': float(row[0]) if row[0] else 0.0,
            'building_count': row[1] if row[1] else 0,
            'total_readings': row[2] if row[2] else 0
        }
        conn.close()
        return result

    def get_top_consumers(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the top N energy-consuming buildings."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT 
                building_id,
                SUM(electricity_consumption) AS total_kwh,
                AVG(electricity_consumption) AS avg_hourly_kwh,
                MAX(electricity_consumption) AS peak_kwh,
                MIN(electricity_consumption) AS min_kwh,
                COUNT(*) AS reading_count
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
            GROUP BY building_id
            ORDER BY total_kwh DESC
            LIMIT ?
        """, (limit,))
        results = []
        for row in cursor.fetchall():
            results.append({
                'building_id': row[0],
                'total_kwh': float(row[1]) if row[1] else 0.0,
                'avg_hourly_kwh': float(row[2]) if row[2] else 0.0,
                'peak_kwh': float(row[3]) if row[3] else 0.0,
                'min_kwh': float(row[4]) if row[4] else 0.0,
                'reading_count': row[5] if row[5] else 0
            })
        conn.close()
        return results

    def get_bottom_consumers(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get the lowest-consuming buildings."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT 
                building_id,
                SUM(electricity_consumption) AS total_kwh,
                AVG(electricity_consumption) AS avg_hourly_kwh,
                COUNT(*) AS reading_count
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
            GROUP BY building_id
            ORDER BY total_kwh ASC
            LIMIT ?
        """, (limit,))
        results = []
        for row in cursor.fetchall():
            results.append({
                'building_id': row[0],
                'total_kwh': float(row[1]) if row[1] else 0.0,
                'avg_hourly_kwh': float(row[2]) if row[2] else 0.0,
                'reading_count': row[3] if row[3] else 0
            })
        conn.close()
        return results

    def get_hourly_profile(self, building_id: Optional[str] = None) -> pd.DataFrame:
        """Get average hourly consumption profile."""
        conn = self._get_connection()
        query = """
            SELECT STRFTIME('%H', timestamp) AS hour_of_day,
                   AVG(electricity_consumption) AS avg_kwh,
                   COUNT(*) AS readings
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL"""
        params = []
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        query += " GROUP BY hour_of_day ORDER BY hour_of_day"

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        # Ensure hour is sorted
        if not df.empty:
            df['hour_of_day'] = pd.to_numeric(df['hour_of_day'], errors='coerce')
            df = df.sort_values('hour_of_day')
        return df

    def get_daily_weekend_comparison(self, building_id: Optional[str] = None) -> pd.DataFrame:
        """Compare weekday vs weekend consumption."""
        conn = self._get_connection()
        query = """
            CASE WHEN STRFTIME('%w', timestamp) IN ('0', '6') THEN 'Weekend'
                 ELSE 'Weekday' END AS day_type,
            AVG(electricity_consumption) AS avg_kwh,
            COUNT(*) AS readings
        FROM energy_readings
        WHERE electricity_consumption IS NOT NULL"""
        params = []
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        query += " GROUP BY day_type"

        df = pd.read_sql_query(query, conn, params=params)
        conn.close()
        return df

    def get_monthly_trends(self) -> pd.DataFrame:
        """Get monthly consumption trends."""
        conn = self._get_connection()
        # Load all data and compute monthly trends in Python
        # since SQLite date functions may not be available
        query = """
            SELECT building_id, electricity_consumption, timestamp
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return pd.DataFrame(columns=['year_month', 'avg_kwh', 'total_kwh', 'readings'])
        
        # Convert timestamp and extract year-month
        df['ts'] = pd.to_datetime(df['timestamp'])
        df['year_month'] = df['ts'].dt.strftime('%Y-%m')
        
        # Group by year-month
        trends = df.groupby('year_month').agg(
            avg_kwh=('electricity_consumption', 'mean'),
            total_kwh=('electricity_consumption', 'sum'),
            readings=('electricity_consumption', 'count')
        ).reset_index()
        
        # Sort by year-month
        trends['year_month'] = pd.Categorical(trends['year_month'], 
                                              categories=sorted(trends['year_month']))
        trends = trends.sort_values('year_month')
        
        # Clean up column names
        trends = trends[['year_month', 'avg_kwh', 'total_kwh', 'readings']]
        trends.columns = ['year_month', 'avg_kwh', 'total_kwh', 'readings']
        
        return trends

    def get_building_variability(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get buildings with highest consumption variability."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(f"""
            SELECT 
                building_id,
                COUNT(*) AS readings,
                AVG(electricity_consumption) AS avg_kwh,
                MAX(electricity_consumption) - MIN(electricity_consumption) AS range_kwh
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
            GROUP BY building_id
            ORDER BY range_kwh DESC
            LIMIT ?
        """, (limit,))
        results = []
        for row in cursor.fetchall():
            results.append({
                'building_id': row[0],
                'readings': row[1],
                'avg_kwh': float(row[2]) if row[2] else 0.0,
                'range_kwh': float(row[3]) if row[3] else 0.0
            })
        conn.close()
        return results

    def get_consumption_by_category(self) -> pd.DataFrame:
        """Get average consumption across building categories."""
        conn = self._get_connection()
        query = """
            SELECT b.primaryspaceusage,
                   AVG(electricity_consumption) AS avg_kwh,
                   COUNT(DISTINCT e.building_id) AS building_count,
                   SUM(electricity_consumption) AS total_kwh
            FROM energy_readings e
            JOIN building_metadata b ON e.building_id = b.building_id
            WHERE electricity_consumption IS NOT NULL
            GROUP BY b.primaryspaceusage"""

        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

    def get_temp_correlation(self) -> pd.DataFrame:
        """Get temperature-consumption correlation per building."""
        conn = self._get_connection()
        # Load data - join on timestamp only since energy_readings may not have site_id
        query = """
            SELECT 
                e.building_id,
                e.electricity_consumption,
                w.airTemperature
            FROM energy_readings e
            JOIN weather_readings w ON e.timestamp = w.timestamp
            WHERE e.electricity_consumption IS NOT NULL 
              AND w.airTemperature IS NOT NULL"""
        
        df = pd.read_sql_query(query, conn)
        conn.close()
        
        if df.empty:
            return pd.DataFrame(columns=['building_id', 'avg_consumption', 'avg_temperature', 'temp_correlation'])
        
        # Compute correlation per building
        correlations = []
        for bldg in df['building_id'].unique():
            bldg_df = df[df['building_id'] == bldg]
            if len(bldg_df) > 2:  # Need at least 3 points for correlation
                corr = bldg_df['electricity_consumption'].corr(bldg_df['airTemperature'])
                correlations.append({
                    'building_id': bldg,
                    'avg_consumption': bldg_df['electricity_consumption'].mean(),
                    'avg_temperature': bldg_df['airTemperature'].mean(),
                    'temp_correlation': corr
                })
        
        if correlations:
            result_df = pd.DataFrame(correlations)
            result_df = result_df.sort_values('temp_correlation', ascending=False)
            return result_df
        else:
            return pd.DataFrame(columns=['building_id', 'avg_consumption', 'avg_temperature', 'temp_correlation'])

    def get_all_kpis(self) -> Dict[str, Any]:
        """Get all key performance indicators."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Total consumption
        cursor.execute("""
            SELECT 
                SUM(electricity_consumption) AS total_kwh,
                COUNT(DISTINCT building_id) AS building_count,
                COUNT(*) AS total_readings,
                AVG(electricity_consumption) AS avg_hourly_kwh,
                MIN(electricity_consumption) AS min_kwh,
                MAX(electricity_consumption) AS max_kwh
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
        """)
        row = cursor.fetchone()
        kpis = {
            'total_kwh': float(row[0]) if row[0] else 0.0,
            'building_count': row[1] if row[1] else 0,
            'total_readings': row[2] if row[2] else 0,
            'avg_hourly_kwh': float(row[3]) if row[3] else 0.0,
            'min_kwh': float(row[4]) if row[4] else 0.0,
            'max_kwh': float(row[4]) if row[4] else 0.0
        }

        # Weekend vs weekday - use separate execute
        cursor.execute("SELECT CASE WHEN STRFTIME('%w', timestamp) IN ('0', '6') THEN 'Weekend' ELSE 'Weekday' END AS day_type, AVG(electricity_consumption) AS avg_kwh, COUNT(*) AS readings FROM energy_readings WHERE electricity_consumption IS NOT NULL GROUP BY day_type")
        weekday_weekend = {}
        for row in cursor.fetchall():
            weekday_weekend[row[0]] = {
                'avg_kwh': float(row[1]) if row[1] else 0.0,
                'readings': row[2] if row[2] else 0
            }

        # Top consumer
        cursor.execute("""
            SELECT building_id, SUM(electricity_consumption) AS total_kwh
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
            GROUP BY building_id
            ORDER BY total_kwh DESC
            LIMIT 1
        """)
        top = cursor.fetchone()
        top_consumer = {
            'building_id': top[0] if top else '',
            'total_kwh': float(top[1]) if top and top[1] else 0.0
        } if top else {}

        conn.close()

        return {
            'total_kwh': kpis.get('total_kwh'),
            'building_count': kpis.get('building_count'),
            'total_readings': kpis.get('total_readings'),
            'avg_hourly_kwh': kpis.get('avg_hourly_kwh'),
            'min_kwh': kpis.get('min_kwh'),
            'max_kwh': kpis.get('max_kwh'),
            'weekday_avg': weekday_weekend.get('Weekday', {}).get('avg_kwh'),
            'weekend_avg': weekday_weekend.get('Weekend', {}).get('avg_kwh'),
            'top_consumer': top_consumer,
            'weekday_weekend': weekday_weekend
        }

    def get_building_rankings(self, limit: int = 10) -> pd.DataFrame:
        """Get building consumption rankings."""
        conn = self._get_connection()
        query = """
            SELECT 
                building_id,
                SUM(electricity_consumption) AS total_consumption,
                AVG(electricity_consumption) AS avg_consumption,
                COUNT(*) AS reading_count
            FROM energy_readings
            WHERE electricity_consumption IS NOT NULL
            GROUP BY building_id
            ORDER BY total_consumption DESC
            LIMIT ?
        """
        df = pd.read_sql_query(query, conn, params=(limit,))
        conn.close()
        return df

    def get_executive_kpis(self) -> Dict[str, Any]:
        """Get executive-level KPIs (compatible with Phase 1 interface)."""
        kpis = self.get_all_kpis()
        kpis['consumption_trend'] = 'stable'  # Default; can be enhanced
        return kpis

    def export_to_csv(self, query: str, output_path: str, 
                      params: Optional[tuple] = None) -> bool:
        """Export query results to CSV."""
        try:
            import pandas as pd
            conn = self._get_connection()
            df = pd.read_sql_query(query, conn, params=params)
            conn.close()
            df.to_csv(output_path, index=False)
            logger.info(f"Exported {len(df)} rows to {output_path}")
            return True
        except Exception as e:
            logger.error(f"Export failed: {e}")
            return False

    def close(self):
        """Close database connection (no-op for SQLite in this implementation)."""
        pass


def main():
    """Test the analytics module."""
    analytics = EnergyAnalytics()

    print("=== All KPIs ===")
    kpis = analytics.get_all_kpis()
    for k, v in kpis.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    print("\n=== Top 5 Consumers ===")
    top = analytics.get_top_consumers(5)
    for t in top:
        print(f"  {t['building_id']}: {t['total_kwh']:.1f} kWh")

    print("\n=== Monthly Trends ===")
    trends = analytics.get_monthly_trends()
    print(f"  Shape: {trends.shape}")
    if not trends.empty:
        print(trends.head())

    print("\n=== Building Variability ===")
    variability = analytics.get_building_variability(5)
    for v in variability:
        print(f"  {v['building_id']}: range={v['range_kwh']:.1f} kWh, avg={v['avg_kwh']:.1f} kWh")

    print("\n=== Consumption by Category ===")
    cat = analytics.get_consumption_by_category()
    print(cat if not cat.empty else "  No data")

    print("\n=== Temperature Correlation ===")
    temp = analytics.get_temp_correlation()
    print(temp if not temp.empty else "  No data")


if __name__ == "__main__":
    main()