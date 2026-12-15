-- EnergySense Database Schema
-- SQLite database for building energy analytics

-- Enable foreign keys
PRAGMA foreign_keys = ON;

-- Buildings table
CREATE TABLE IF NOT EXISTS buildings (
    building_id TEXT PRIMARY KEY,
    building_type TEXT,
    primary_use TEXT,
    site_id TEXT,
    latitude REAL,
    longitude REAL,
    timezone TEXT,
    gross_floor_area REAL,
    year_built INTEGER,
    floor_count INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Energy readings table (long format)
CREATE TABLE IF NOT EXISTS energy_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    electricity_consumption REAL,
    consumption_unit TEXT DEFAULT 'kWh',
    hour INTEGER,
    day INTEGER,
    day_of_week INTEGER,
    month INTEGER,
    year INTEGER,
    is_weekend BOOLEAN,
    quarter INTEGER,
    rolling_mean_24h REAL,
    rolling_std_24h REAL,
    rolling_min_24h REAL,
    rolling_max_24h REAL,
    temperature REAL,
    temperature_unit TEXT DEFAULT 'Celsius',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (building_id) REFERENCES buildings(building_id)
);

-- Weather readings table
CREATE TABLE IF NOT EXISTS weather_readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TIMESTAMP NOT NULL UNIQUE,
    temperature REAL,
    temperature_unit TEXT DEFAULT 'Celsius',
    humidity REAL,
    wind_speed REAL,
    wind_direction REAL,
    pressure REAL,
    precipitation REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Anomaly results table
CREATE TABLE IF NOT EXISTS anomaly_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    electricity_consumption REAL,
    anomaly_score REAL,
    is_anomaly BOOLEAN,
    model_name TEXT DEFAULT 'IsolationForest',
    model_version TEXT,
    contamination REAL,
    features_used TEXT, -- JSON string of feature names
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (building_id) REFERENCES buildings(building_id)
);

-- Forecasts table
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id TEXT NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    actual_consumption REAL,
    predicted_consumption REAL,
    model_name TEXT,
    model_version TEXT,
    horizon_hours INTEGER,
    mae REAL,
    rmse REAL,
    mape REAL,
    is_future BOOLEAN DEFAULT 0, -- 1 for future predictions, 0 for test set
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (building_id) REFERENCES buildings(building_id)
);

-- Recommendations table
CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    building_id TEXT NOT NULL,
    recommendation_type TEXT NOT NULL,
    pattern_detected TEXT,
    supporting_metric TEXT,
    description TEXT,
    priority TEXT, -- High, Medium, Low
    suggested_investigation TEXT,
    confidence REAL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (building_id) REFERENCES buildings(building_id)
);

-- Data quality logs table
CREATE TABLE IF NOT EXISTS data_quality_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    check_name TEXT NOT NULL,
    table_name TEXT,
    building_id TEXT,
    status TEXT, -- PASS, WARN, FAIL
    message TEXT,
    details TEXT, -- JSON
    checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_energy_building_timestamp 
    ON energy_readings(building_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_energy_timestamp 
    ON energy_readings(timestamp);

CREATE INDEX IF NOT EXISTS idx_energy_building 
    ON energy_readings(building_id);

CREATE INDEX IF NOT EXISTS idx_weather_timestamp 
    ON weather_readings(timestamp);

CREATE INDEX IF NOT EXISTS idx_anomaly_building_timestamp 
    ON anomaly_results(building_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_anomaly_building 
    ON anomaly_results(building_id);

CREATE INDEX IF NOT EXISTS idx_forecast_building_timestamp 
    ON forecasts(building_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_recommendations_building 
    ON recommendations(building_id);

CREATE INDEX IF NOT EXISTS idx_recommendations_priority 
    ON recommendations(priority);

-- Views for common queries

-- Daily consumption per building
CREATE VIEW IF NOT EXISTS daily_consumption AS
SELECT 
    building_id,
    DATE(timestamp) as date,
    SUM(electricity_consumption) as total_consumption,
    AVG(electricity_consumption) as avg_consumption,
    MAX(electricity_consumption) as peak_consumption,
    MIN(electricity_consumption) as min_consumption,
    COUNT(*) as reading_count
FROM energy_readings
GROUP BY building_id, DATE(timestamp);

-- Monthly consumption per building
CREATE VIEW IF NOT EXISTS monthly_consumption AS
SELECT 
    building_id,
    strftime('%Y-%m', timestamp) as year_month,
    SUM(electricity_consumption) as total_consumption,
    AVG(electricity_consumption) as avg_consumption,
    MAX(electricity_consumption) as peak_consumption,
    COUNT(*) as reading_count
FROM energy_readings
GROUP BY building_id, strftime('%Y-%m', timestamp);

-- Hourly profile per building
CREATE VIEW IF NOT EXISTS hourly_profile AS
SELECT 
    building_id,
    hour,
    AVG(electricity_consumption) as avg_consumption,
    MAX(electricity_consumption) as peak_consumption,
    MIN(electricity_consumption) as min_consumption,
    COUNT(*) as reading_count
FROM energy_readings
GROUP BY building_id, hour;

-- Building summary
CREATE VIEW IF NOT EXISTS building_summary AS
SELECT 
    b.building_id,
    b.building_type,
    b.primary_use,
    b.gross_floor_area,
    COUNT(er.id) as total_readings,
    SUM(er.electricity_consumption) as total_consumption,
    AVG(er.electricity_consumption) as avg_consumption,
    MAX(er.electricity_consumption) as peak_consumption,
    MIN(er.timestamp) as first_reading,
    MAX(er.timestamp) as last_reading,
    COUNT(CASE WHEN ar.is_anomaly = 1 THEN 1 END) as anomaly_count
FROM buildings b
LEFT JOIN energy_readings er ON b.building_id = er.building_id
LEFT JOIN anomaly_results ar ON b.building_id = ar.building_id
GROUP BY b.building_id;

-- Anomaly summary
CREATE VIEW IF NOT EXISTS anomaly_summary AS
SELECT 
    building_id,
    COUNT(*) as total_anomalies,
    AVG(anomaly_score) as avg_anomaly_score,
    MAX(anomaly_score) as max_anomaly_score,
    MIN(timestamp) as first_anomaly,
    MAX(timestamp) as last_anomaly
FROM anomaly_results
WHERE is_anomaly = 1
GROUP BY building_id;