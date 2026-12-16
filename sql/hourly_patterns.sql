-- EnergySense SQL Analytics
-- Hourly Patterns Queries
-- Database: data/energysense.db

-- 4. What is the average hourly consumption per building?
SELECT 
    building_id,
    AVG(electricity_consumption) AS avg_hourly_kwh,
    COUNT(*) AS readings
FROM energy_readings
WHERE electricity_consumption IS NOT NULL
GROUP BY building_id;

-- 5. How does electricity consumption vary by hour of day?
SELECT 
    STRFTIME('%H', timestamp) AS hour_of_day,
    AVG(electricity_consumption) AS avg_kwh,
    MAX(electricity_consumption) AS peak_kwh,
    MIN(electricity_consumption) AS min_kwh,
    COUNT(*) AS readings
FROM energy_readings
WHERE electricity_consumption IS NOT NULL
GROUP BY hour_of_day
ORDER BY hour_of_day;

-- 6. How does consumption vary by day of week?
SELECT 
    CASE WHEN STRFTIME('%w', timestamp) IN ('0', '6') THEN 'Weekend'
         ELSE 'Weekday' END AS day_type,
    AVG(electricity_consumption) AS avg_kwh,
    MAX(electricity_consumption) AS peak_kwh,
    MIN(electricity_consumption) AS min_kwh,
    COUNT(*) AS readings
FROM energy_readings
WHERE electricity_consumption IS NOT NULL
GROUP BY day_type
ORDER BY day_type;

-- 7. What are the monthly consumption trends?
SELECT 
    STRFTIME('%Y-%m', timestamp) AS year_month,
    AVG(electricity_consumption) AS avg_kwh,
    SUM(electricity_consumption) AS total_kwh,
    COUNT(*) AS readings
FROM energy_readings
WHERE electricity_consumption IS NOT NULL
GROUP BY year_month
ORDER BY year_month;