-- EnergySense SQL Analytics
-- Building Consumption Queries
-- Database: data/energysense.db

-- 1. Total electricity consumption across all selected buildings
SELECT 
    SUM(electricity_consumption) AS total_kwh,
    COUNT(DISTINCT building_id) AS building_count,
    COUNT(*) AS total_readings
FROM energy_readings
WHERE electricity_consumption IS NOT NULL;

-- 2. Which buildings consume the most electricity?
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
LIMIT 10;

-- 3. Which buildings have the lowest consumption?
SELECT 
    building_id,
    SUM(electricity_consumption) AS total_kwh,
    AVG(electricity_consumption) AS avg_hourly_kwh,
    COUNT(*) AS reading_count
FROM energy_readings
WHERE electricity_consumption IS NOT NULL
GROUP BY building_id
ORDER BY total_kwh ASC
LIMIT 10;