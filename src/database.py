"""
Database Module for EnergySense

Handles SQLite database operations including schema creation, data insertion,
and analytical queries.
"""

import logging
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Generator
import pandas as pd
import yaml
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages SQLite database connections and operations."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize database manager with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.db_config = self.config['database']
        self.db_path = Path(self.db_config['path'])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # SQLAlchemy engine
        self.engine = create_engine(
            f"sqlite:///{self.db_path}",
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
            echo=False
        )
        self.Session = sessionmaker(bind=self.engine)
        
        logger.info(f"Database initialized at {self.db_path}")

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Get a raw SQLite connection with context management."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def get_session(self):
        """Get a SQLAlchemy session with context management."""
        session = self.Session()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def initialize_schema(self) -> bool:
        """Create database schema from SQL file."""
        schema_path = Path("database/schema.sql")
        if not schema_path.exists():
            logger.error(f"Schema file not found: {schema_path}")
            return False
        
        with open(schema_path, 'r') as f:
            schema_sql = f.read()
        
        # Split by semicolon and execute each statement
        statements = [s.strip() for s in schema_sql.split(';') if s.strip()]
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            for stmt in statements:
                try:
                    cursor.execute(stmt)
                except sqlite3.Error as e:
                    logger.warning(f"Schema statement failed: {e}\nStatement: {stmt[:100]}...")
        
        logger.info("Database schema initialized")
        return True

    def check_tables_exist(self) -> Dict[str, bool]:
        """Check which tables exist in the database."""
        inspector = inspect(self.engine)
        tables = inspector.get_table_names()
        expected = ['buildings', 'energy_readings', 'weather_readings', 
                    'anomaly_results', 'forecasts', 'recommendations', 'data_quality_logs']
        return {table: table in tables for table in expected}

    def insert_buildings(self, df: pd.DataFrame) -> int:
        """Insert or update building metadata."""
        if df.empty:
            return 0
        
        # Prepare data
        cols = ['building_id', 'building_type', 'primary_use', 'site_id', 
                'latitude', 'longitude', 'timezone', 'gross_floor_area', 
                'year_built', 'floor_count']
        
        # Only keep columns that exist
        available_cols = [c for c in cols if c in df.columns]
        df_insert = df[available_cols].copy()
        
        # Remove duplicates
        df_insert = df_insert.drop_duplicates(subset=['building_id'])
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Build upsert query
            placeholders = ', '.join(['?' for _ in available_cols])
            col_names = ', '.join(available_cols)
            update_clause = ', '.join([f"{c}=excluded.{c}" for c in available_cols if c != 'building_id'])
            
            query = f"""
                INSERT INTO buildings ({col_names})
                VALUES ({placeholders})
                ON CONFLICT(building_id) DO UPDATE SET {update_clause}
            """
            
            data = df_insert[available_cols].values.tolist()
            cursor.executemany(query, data)
            inserted = cursor.rowcount
        
        logger.info(f"Inserted/updated {inserted} buildings")
        return inserted

    def insert_energy_readings(self, df: pd.DataFrame, batch_size: int = 10000) -> int:
        """Insert energy readings in batches."""
        if df.empty:
            return 0
        
        required_cols = ['building_id', 'timestamp', 'electricity_consumption',
                         'hour', 'day', 'day_of_week', 'month', 'year', 
                         'is_weekend', 'quarter']
        
        # Add optional columns if present
        optional_cols = ['rolling_mean_24h', 'rolling_std_24h', 'rolling_min_24h', 
                         'rolling_max_24h', 'temperature']
        
        all_cols = required_cols + [c for c in optional_cols if c in df.columns]
        
        # Ensure all required columns exist
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        df_insert = df[all_cols].copy()
        
        # Convert boolean to int
        if 'is_weekend' in df_insert.columns:
            df_insert['is_weekend'] = df_insert['is_weekend'].astype(int)
        
        # Convert timestamp to string for SQLite
        df_insert['timestamp'] = pd.to_datetime(df_insert['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        col_names = ', '.join(all_cols)
        placeholders = ', '.join(['?' for _ in all_cols])
        query = f"INSERT INTO energy_readings ({col_names}) VALUES ({placeholders})"
        
        total_inserted = 0
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            for i in range(0, len(df_insert), batch_size):
                batch = df_insert.iloc[i:i+batch_size]
                data = batch[all_cols].values.tolist()
                cursor.executemany(query, data)
                total_inserted += cursor.rowcount
                
                if (i // batch_size + 1) % 10 == 0:
                    logger.info(f"Inserted {total_inserted} energy readings...")
        
        logger.info(f"Total energy readings inserted: {total_inserted}")
        return total_inserted

    def insert_weather_readings(self, df: pd.DataFrame) -> int:
        """Insert weather readings."""
        if df.empty:
            return 0
        
        cols = ['timestamp', 'temperature', 'humidity', 'wind_speed', 
                'wind_direction', 'pressure', 'precipitation']
        
        available_cols = [c for c in cols if c in df.columns]
        df_insert = df[available_cols].copy()
        df_insert['timestamp'] = pd.to_datetime(df_insert['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        col_names = ', '.join(available_cols)
        placeholders = ', '.join(['?' for _ in available_cols])
        query = f"INSERT OR IGNORE INTO weather_readings ({col_names}) VALUES ({placeholders})"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            data = df_insert[available_cols].values.tolist()
            cursor.executemany(query, data)
            inserted = cursor.rowcount
        
        logger.info(f"Inserted {inserted} weather readings")
        return inserted

    def insert_anomaly_results(self, df: pd.DataFrame) -> int:
        """Insert anomaly detection results."""
        if df.empty:
            return 0
        
        cols = ['building_id', 'timestamp', 'electricity_consumption', 
                'anomaly_score', 'is_anomaly', 'model_name', 'model_version',
                'contamination', 'features_used']
        
        available_cols = [c for c in cols if c in df.columns]
        df_insert = df[available_cols].copy()
        df_insert['timestamp'] = pd.to_datetime(df_insert['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        df_insert['is_anomaly'] = df_insert['is_anomaly'].astype(int)
        
        col_names = ', '.join(available_cols)
        placeholders = ', '.join(['?' for _ in available_cols])
        query = f"INSERT INTO anomaly_results ({col_names}) VALUES ({placeholders})"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            data = df_insert[available_cols].values.tolist()
            cursor.executemany(query, data)
            inserted = cursor.rowcount
        
        logger.info(f"Inserted {inserted} anomaly results")
        return inserted

    def insert_forecasts(self, df: pd.DataFrame) -> int:
        """Insert forecasting results."""
        if df.empty:
            return 0
        
        cols = ['building_id', 'timestamp', 'actual_consumption', 'predicted_consumption',
                'model_name', 'model_version', 'horizon_hours', 'mae', 'rmse', 'mape', 'is_future']
        
        available_cols = [c for c in cols if c in df.columns]
        df_insert = df[available_cols].copy()
        df_insert['timestamp'] = pd.to_datetime(df_insert['timestamp']).dt.strftime('%Y-%m-%d %H:%M:%S')
        
        if 'is_future' in df_insert.columns:
            df_insert['is_future'] = df_insert['is_future'].astype(int)
        
        col_names = ', '.join(available_cols)
        placeholders = ', '.join(['?' for _ in available_cols])
        query = f"INSERT INTO forecasts ({col_names}) VALUES ({placeholders})"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            data = df_insert[available_cols].values.tolist()
            cursor.executemany(query, data)
            inserted = cursor.rowcount
        
        logger.info(f"Inserted {inserted} forecast records")
        return inserted

    def insert_recommendations(self, df: pd.DataFrame) -> int:
        """Insert energy efficiency recommendations."""
        if df.empty:
            return 0
        
        cols = ['building_id', 'recommendation_type', 'pattern_detected', 
                'supporting_metric', 'description', 'priority', 
                'suggested_investigation', 'confidence']
        
        available_cols = [c for c in cols if c in df.columns]
        df_insert = df[available_cols].copy()
        
        col_names = ', '.join(available_cols)
        placeholders = ', '.join(['?' for _ in available_cols])
        query = f"INSERT INTO recommendations ({col_names}) VALUES ({placeholders})"
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            data = df_insert[available_cols].values.tolist()
            cursor.executemany(query, data)
            inserted = cursor.rowcount
        
        logger.info(f"Inserted {inserted} recommendations")
        return inserted

    def execute_query(self, query: str, params: Optional[Tuple] = None) -> pd.DataFrame:
        """Execute a SELECT query and return DataFrame."""
        with self.engine.connect() as conn:
            result = pd.read_sql(text(query), conn, params=params)
        return result

    def execute_update(self, query: str, params: Optional[Tuple] = None) -> int:
        """Execute an UPDATE/DELETE query and return row count."""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
            return cursor.rowcount

    # ============================================================
    # Analytical Queries
    # ============================================================

    def get_total_consumption(self, building_id: Optional[str] = None,
                              start_date: Optional[str] = None,
                              end_date: Optional[str] = None) -> float:
        """Get total electricity consumption."""
        query = "SELECT SUM(electricity_consumption) as total FROM energy_readings WHERE 1=1"
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        df = self.execute_query(query, tuple(params) if params else None)
        return float(df['total'].iloc[0]) if not df.empty and df['total'].iloc[0] is not None else 0.0

    def get_average_consumption(self, building_id: Optional[str] = None,
                                start_date: Optional[str] = None,
                                end_date: Optional[str] = None) -> float:
        """Get average hourly electricity consumption."""
        query = "SELECT AVG(electricity_consumption) as avg FROM energy_readings WHERE 1=1"
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        df = self.execute_query(query, tuple(params) if params else None)
        return float(df['avg'].iloc[0]) if not df.empty and df['avg'].iloc[0] is not None else 0.0

    def get_peak_consumption(self, building_id: Optional[str] = None,
                             start_date: Optional[str] = None,
                             end_date: Optional[str] = None) -> Dict[str, Any]:
        """Get peak consumption with timestamp."""
        query = """
            SELECT building_id, timestamp, electricity_consumption as peak 
            FROM energy_readings 
            WHERE electricity_consumption = (
                SELECT MAX(electricity_consumption) FROM energy_readings WHERE 1=1
        """
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += ")"
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        df = self.execute_query(query, tuple(params) if params else None)
        if not df.empty:
            return df.iloc[0].to_dict()
        return {}

    def get_building_consumption(self, start_date: Optional[str] = None,
                                 end_date: Optional[str] = None) -> pd.DataFrame:
        """Get consumption per building."""
        query = """
            SELECT 
                building_id,
                SUM(electricity_consumption) as total_consumption,
                AVG(electricity_consumption) as avg_consumption,
                MAX(electricity_consumption) as peak_consumption,
                MIN(electricity_consumption) as min_consumption,
                COUNT(*) as reading_count
            FROM energy_readings
            WHERE 1=1
        """
        params = []
        
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " GROUP BY building_id ORDER BY total_consumption DESC"
        
        return self.execute_query(query, tuple(params) if params else None)

    def get_daily_consumption(self, building_id: Optional[str] = None,
                              start_date: Optional[str] = None,
                              end_date: Optional[str] = None) -> pd.DataFrame:
        """Get daily consumption trends."""
        query = """
            SELECT 
                DATE(timestamp) as date,
                building_id,
                SUM(electricity_consumption) as total_consumption,
                AVG(electricity_consumption) as avg_consumption,
                MAX(electricity_consumption) as peak_consumption
            FROM energy_readings
            WHERE 1=1
        """
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " GROUP BY DATE(timestamp), building_id ORDER BY date"
        
        return self.execute_query(query, tuple(params) if params else None)

    def get_hourly_profile(self, building_id: Optional[str] = None,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> pd.DataFrame:
        """Get average hourly consumption profile."""
        query = """
            SELECT 
                hour,
                building_id,
                AVG(electricity_consumption) as avg_consumption,
                MAX(electricity_consumption) as peak_consumption,
                MIN(electricity_consumption) as min_consumption,
                COUNT(*) as reading_count
            FROM energy_readings
            WHERE 1=1
        """
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " GROUP BY hour, building_id ORDER BY hour"
        
        return self.execute_query(query, tuple(params) if params else None)

    def get_weekday_weekend_comparison(self, building_id: Optional[str] = None,
                                       start_date: Optional[str] = None,
                                       end_date: Optional[str] = None) -> pd.DataFrame:
        """Compare weekday vs weekend consumption."""
        query = """
            SELECT 
                building_id,
                is_weekend,
                AVG(electricity_consumption) as avg_consumption,
                MAX(electricity_consumption) as peak_consumption,
                COUNT(*) as reading_count
            FROM energy_readings
            WHERE 1=1
        """
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " GROUP BY building_id, is_weekend"
        
        return self.execute_query(query, tuple(params) if params else None)

    def get_monthly_consumption(self, building_id: Optional[str] = None,
                                start_date: Optional[str] = None,
                                end_date: Optional[str] = None) -> pd.DataFrame:
        """Get monthly consumption trends."""
        query = """
            SELECT 
                strftime('%Y-%m', timestamp) as year_month,
                building_id,
                SUM(electricity_consumption) as total_consumption,
                AVG(electricity_consumption) as avg_consumption,
                MAX(electricity_consumption) as peak_consumption,
                COUNT(*) as reading_count
            FROM energy_readings
            WHERE 1=1
        """
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += " GROUP BY strftime('%Y-%m', timestamp), building_id ORDER BY year_month"
        
        return self.execute_query(query, tuple(params) if params else None)

    def get_top_consumers(self, limit: int = 5,
                          start_date: Optional[str] = None,
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """Get top N energy-consuming buildings."""
        query = """
            SELECT 
                building_id,
                SUM(electricity_consumption) as total_consumption,
                AVG(electricity_consumption) as avg_consumption,
                COUNT(*) as reading_count
            FROM energy_readings
            WHERE 1=1
        """
        params = []
        
        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)
        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)
        
        query += f" GROUP BY building_id ORDER BY total_consumption DESC LIMIT {limit}"
        
        return self.execute_query(query, tuple(params) if params else None)

    def get_data_quality_stats(self) -> Dict[str, Any]:
        """Get data quality statistics."""
        stats = {}
        
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # Total readings
            cursor.execute("SELECT COUNT(*) FROM energy_readings")
            stats['total_readings'] = cursor.fetchone()[0]
            
            # Buildings count
            cursor.execute("SELECT COUNT(DISTINCT building_id) FROM energy_readings")
            stats['building_count'] = cursor.fetchone()[0]
            
            # Date range
            cursor.execute("SELECT MIN(timestamp), MAX(timestamp) FROM energy_readings")
            min_ts, max_ts = cursor.fetchone()
            stats['date_range'] = {'start': min_ts, 'end': max_ts}
            
            # Missing consumption
            cursor.execute("SELECT COUNT(*) FROM energy_readings WHERE electricity_consumption IS NULL")
            stats['missing_consumption'] = cursor.fetchone()[0]
            
            # Negative consumption
            cursor.execute("SELECT COUNT(*) FROM energy_readings WHERE electricity_consumption < 0")
            stats['negative_consumption'] = cursor.fetchone()[0]
            
            # Readings per building
            cursor.execute("""
                SELECT building_id, COUNT(*) as cnt 
                FROM energy_readings 
                GROUP BY building_id
            """)
            building_counts = {row[0]: row[1] for row in cursor.fetchall()}
            stats['readings_per_building'] = building_counts
            
            # Anomaly count
            cursor.execute("SELECT COUNT(*) FROM anomaly_results WHERE is_anomaly = 1")
            stats['anomaly_count'] = cursor.fetchone()[0]
            
            # Buildings with anomalies
            cursor.execute("SELECT COUNT(DISTINCT building_id) FROM anomaly_results WHERE is_anomaly = 1")
            stats['buildings_with_anomalies'] = cursor.fetchone()[0]
        
        return stats

    def get_temperature_consumption_correlation(self, building_id: Optional[str] = None) -> float:
        """Calculate correlation between temperature and consumption."""
        query = """
            SELECT temperature, electricity_consumption 
            FROM energy_readings 
            WHERE temperature IS NOT NULL AND electricity_consumption IS NOT NULL
        """
        params = []
        
        if building_id:
            query += " AND building_id = ?"
            params.append(building_id)
        
        df = self.execute_query(query, tuple(params) if params else None)
        
        if len(df) < 2:
            return 0.0
        
        return float(df['temperature'].corr(df['electricity_consumption']))

    def close(self):
        """Close database connections."""
        self.engine.dispose()
        logger.info("Database connections closed")


def main():
    """Main function for command-line usage."""
    logging.basicConfig(level=logging.INFO)
    db = DatabaseManager()
    db.initialize_schema()
    
    # Check tables
    tables = db.check_tables_exist()
    print("Tables:", tables)
    
    db.close()


if __name__ == "__main__":
    main()