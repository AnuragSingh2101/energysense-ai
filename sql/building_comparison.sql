-- EnergySense SQL Analytics
-- Building Comparison Queries
-- Database: data/energysense.db

-- 8. Which buildings show the highest variability?
SELECT 
    building_id,
    COUNT(*) AS readings,
    AVG(electricity_consumption) AS avg_kwh,
    STDEV(electricity_consumption) AS std_kwh,
    MAX(electricity_consumption) - MIN(electricity_consumption) AS range_kwh
FROM energy_readings
WHERE electricity_consumption IS NOT NULL
GROUP BY building_id
ORDER BY std_kwh DESC
LIMIT 10;

-- 9. How does electricity consumption differ across building usage categories?
SELECT 
    b.primaryspaceusage,
    AVG(e electricity_consumption) AS avg_kwh,
    COUNT(DISTINCT e.building_id) AS building_count,
    SUM(e electricity_consumption) AS total_kwh
FROM energy_readings e
JOIN building_metadata b ON e.building_id = b.building_id
WHERE e.electricity_consumption IS NOT NULL
GROUP BY b.primaryspaceusage
ORDER BY total_kwh DESC;

-- 10. Is there an observable relationship between outside temperature and electricity consumption?
-- Using combined dataset approach via join with weather
SELECT 
    e.building_id,
    AVG(e.electricity_consumption) AS avg_consumption,
    AVG(w.airTemperature) AS avg_temperature,
    CORR(e.electricity_consumption, w.airTemperature) AS temp_correlation
FROM energy_readings e
JOIN weather_readings w ON e.timestamp = w.timestamp 
    AND (e.site_id = w.site_id OR 1=1)  -- simplified join
WHERE e.electricity_consumption IS NOT NULL 
  AND w.airTemperature IS NOT NULL
GROUP BY e.building_id
ORDER BY temp_correlation DESC;