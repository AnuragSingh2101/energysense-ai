# EnergySense AI — Architecture Documentation

## Overall Architecture

EnergySense AI is a seven-phase building energy analytics platform that transforms raw hourly energy meter data from the Building Data Genome Project 2 (BDG2) into actionable intelligence through an end-to-end pipeline:

```
Raw BDG2 Data → Data Ingestion → Preprocessing → SQLite Database → EDA & SQL Analytics
         ↓                                          ↓                           ↓
    Anomaly Detection                       Forecasting              Optimization Recommendations
         ↓                                          ↓                           ↓
        Streamlit Dashboard <---------------------- Priority Scoring
```

### Data Ingestion Workflow

1. **`scripts/inspect_data.py`** — Inspects raw BDG2 electricity.csv, validates structure, reports statistics (140,352 readings, 8 buildings, null/zero handling)
2. **`scripts/prepare_data.py`** — Main preprocessing pipeline:
   - Loads raw electricity.csv and building_metadata.csv
   - Melts from wide to long format: `(timestamp, building_id, electricity_consumption)`
   - Selects 8 buildings with ≥70% data coverage
   - Preserves valid `0.0` readings; short gaps (≤6 hours) linearly interpolated; longer gaps left as `NaN`
   - Adds time features: `hour`, `day`, `month`, `day_of_week`
   - Writes `data/processed/energy_readings.csv`, `building_metadata.csv`, `weather_readings.csv`, `energy_weather_combined.csv`
   - Initializes SQLite database `data/processed/energysense.db` with schema from `database/schema.sql`

### Data Preprocessing

- **Missing values**: 1,431 null consumptions handled via forward-fill (limit 6) + interpolation
- **Zero readings**: 25,745 zero readings preserved as valid (not treated as missing)
- **Building selection**: 8 buildings with ≥70% data coverage from the BDG2 dataset
- **Time features**: `hour` (0-23), `day` (1-31), `month` (1-12), `day_of_week` (0=Monday, 6=Sunday), `is_weekend`, `quarter`
- **Database**: SQLite with 7 tables (`buildings`, `energy_readings`, `weather_readings`, `anomaly_results`, `forecasts`, `recommendations`, `data_quality_logs`) and 5 materialized views

### SQLite Analytics

The database schema (`database/schema.sql`) defines 7 tables and 5 views:

| Table | Purpose |
|-------|---------|
| `buildings` | Building metadata (type, primary use, area, year built, occupants, etc.) |
| `energy_readings` | Hourly electricity consumption (long format) |
| `weather_readings` | Hourly temperature, humidity, wind, precipitation |
| `anomaly_results` | Isolation Forest anomaly scores per reading |
| `forecasts` | Actual vs predicted consumption, model metadata |
| `recommendations` | Rule-based energy efficiency recommendations |
| `data_quality_logs` | Inspection checklist results |

| View | Purpose |
|------|---------|
| `daily_consumption` | Per-building daily aggregation |
| `monthly_consumption` | Per-building monthly aggregation |
| `hourly_profile` | Per-building average by hour-of-day |
| `building_summary` | Building-level summary (consumption, anomaly count, period) |
| `anomaly_summary` | Per-building anomaly statistics |

### Anomaly Detection

- **Algorithm**: Isolation Forest from scikit-learn
- **Configuration**: contamination=0.01, n_estimators=100, random_state=42
- **Features**: `hour`, `day_of_week`, `consumption`, `rolling_mean_24h`, `rolling_std_24h`
- **Outputs**: 
  - `data/processed/anomaly_results.parquet` — per-reading anomaly scores, severity, method, timestamp
  - `data/processed/anomaly_events.parquet` — grouped anomaly events (start/end timestamps, duration, max severity)
  - Database `anomaly_results` table and `anomaly_summary` view
- **Graceful degradation**: When parquet files don't exist, system returns empty DataFrames with expected columns (no crashes)
- **Score range**: Typically -0.5 to 0.5; negative scores indicate anomalies (flagged when `is_anomaly=True`)

### Forecasting

- **Models**: Multiple baselines + ML models (Seasonal Naive, Moving Average, Linear Regression, Random Forest)
- **Configuration** (from `config/settings.yaml`):
  - Forecast horizon: 24 hours
  - Test size: 20% of data
  - Seasonal period: 24 hours (hourly data)
  - MA window: 24 hours
  - Models to evaluate: seasonal_naive, moving_average, linear_regression
- **Pipeline**:
  1. Prepare building data (sort by timestamp, set as index, ensure hourly frequency)
  2. Forward-fill missing values (limit=6)
  3. Create time features (hour, day_of_week, day, month, year, is_weekend, quarter)
  4. Cyclical encoding (sin/cos for hour, day_of_week, month)
  5. Lag features (1h, 2h, 3h, 6h, 12h, 24h, 48h, 168h)
  6. Rolling features (6h, 12h, 24h, 168h moving mean/std)
  7. Split into train/test (last 20% = test set)
  8. Train each model and evaluate (MAE, RMSE, MAPE on test set)
  9. Generate 24-hour future forecast
  10. Persist results to `data/processed/forecasts.parquet` and SQLite `forecasts` table
- **Outputs**:
  - `data/processed/forecasts.parquet` — per-timestamp actual/predicted/consumption, model_name, horizon_hours, is_future flag
  - Database `forecasts` table with mae, rmse, mape per model per building
  - Graceful degradation when parquet absent

### Optimization Recommendations

- **7 rule-based detectors**:
  - Rule A: Persistent high consumption
  - Rule B: High overnight consumption (10PM-6AM)
  - Rule C: Peak demand opportunity
  - Rule D: Repeated anomalies
  - Rule E: High energy intensity (kWh/sqm)
  - Rule F: Forecasted demand increase
  - Rule G: Consumption variability
- **Priority scoring** (6 factors, weight 0-1 → category):
  - magnitude (0.25) + persistence (0.20) + detection_methods (0.15) + forecast_impact (0.15) + anomaly_severity (0.10) + data_quality (0.10) → score 0-1 → category (critical ≥0.8, high ≥0.6, medium ≥0.3, low <0.3)
- **Outputs**: 13 recommendations across 8 buildings, CSV export (`data/processed/energy_recommendations.csv`), markdown report (`reports/optimization/recommendation_report.md`)
- **Design notes**: Priority = operational review ranking (not financial savings); Confidence = evidence completeness (not calibrated probability); Cost analysis not implemented (no tariff data)

### Streamlit Dashboard

- **6-page multi-page application** (`dashboard/app.py`):
  1. **Executive Overview** — KPI cards, daily trend, top buildings, hourly profile, weekday/weekend comparison, temperature correlation, building summary table
  2. **Building Analytics** — Building metadata, hourly/daily/monthly profiles, multi-building comparison with area normalization
  3. **Anomaly Monitoring** — Anomaly time series (normal + highlighted), distribution by building/hour, anomaly details table, download CSV, clear explanation that flags are statistical unusualness not confirmed failures
  4. **Energy Forecasting** — Actual vs predicted (test set), future 24-hour forecast, model comparison, residual analysis placeholder, recommendations tie-in
  5. **Optimization Recommendations** — Priority/type breakdowns, interactive recommendation table, status update flow (New/In Progress/Resolved/Dismissed), CSV download
  6. **Data Quality & Reports** — Overview metrics, date range, readings per building bar chart, dataset availability checks (✅/❌ icons), CSV exports
- **Global sidebar filters**: building selection, category filter, date range, priority filter, status filter, reset button
- **Graceful degradation**: All phases handle missing Phase 3/4 artifacts (anomaly parquet, forecast parquet) by returning empty DataFrames with expected columns
- **Launch command**: `streamlit run dashboard\app.py` (requires `sys.path.insert(0, str(Path(__file__).parent.parent))` for package import)

### Data Flow Between Components

```
Raw BDG2 CSV
       ↓
scripts/prepare_data.py
       ↓
data/processed/ CSVs + SQLite database
       ↓
Multiple parallel pipelines:
   │
   ├────► src/analytics.py → SQL queries → EDA insights
   │
   ├────► src/anomaly_detection.py → Isolation Forest → anomaly_results.parquet + anomaly_events.parquet
   │
   ├────► src/forecasting.py → ML models → forecasts.parquet + database forecasts table
   │
   ├────► src/optimization_rules.py → 7 rule evaluators → deduplicate → score → 13 recommendations
   │
   └────► dashboard/ → Streamlit app (6 pages) ←─ sidebar filters ←─ cached data loading
```

### Technology Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| Language | Python 3.11+ | Core scripting |
| Data Processing | pandas, numpy | Data manipulation, feature engineering |
| Database | SQLite, SQLAlchemy | Local persistence, 15+ analytical queries |
| ML/Stats | scikit-learn, statsmodels | Isolation Forest anomaly detection, time-series forecasting |
| Visualization | Plotly | Interactive charts (line, bar, pie, hourly profile) |
| Dashboard | Streamlit | 6-page multi-page web application |
| Config | YAML (pyyaml) | Centralized configuration |
| Linting/Format | ruff | Code quality and formatting |
| Testing | pytest | Unit and integration tests |
| Packaging | pip, requirements.txt, pyproject.toml | Dependency management |

### Folder Structure

```
EnergySense/
├── .venv/                      # Python venv (gitignored)
├── .gitignore                  # Exclusions (to be updated)
├── LICENSE                     # MIT license
├── README.md                   # Project overview (Phase 7: being rewritten)
├── requirements.txt            # Runtime dependencies (to be cleaned)
├── requirements-dev.txt        # Dev dependencies (to be created)
├── config/
│   └── settings.yaml           # Application configuration
├── database/
│   ├── schema.sql              # SQL schema (7 tables, 5 views)
│   └── energysense.db          # Production database (gitignored)
├── artifacts/                  # Model checkpoints (gitignored)
├── data/
│   ├── raw/                    # Raw BDG2 data (gitignored)
│   └── processed/              # Processed data (gitignored)
│       ├── energy_readings.csv
│       ├── building_metadata.csv
│       ├── weather_readings.csv
│       ├── energy_weather_combined.csv
│       ├── anomaly_results.parquet
│       ├── anomaly_events.parquet
│       ├── forecasts.parquet
│       └── energy_recommendations.csv
├── dashboard/                  # Phase 6 Dashboard
│   ├── __init__.py
│   ├── app.py                  # Main entry point (sys.path fix)
│   ├── data_loader.py          # Shared data layer (6 cached functions)
│   ├── filters.py              # Sidebar global filters + KPI cards
│   ├── utils.py                # UI components (12 chart/table/formatting functions)
│   └── pages/                  # 6 page modules
│       ├── 01_Executive_Overview.py
│       ├── 02_Building_Analytics.py
│       ├── 03_Anomaly_Monitoring.py
│       ├── 04_Energy_Forecasting.py
│       ├── 05_Optimization_Recommendations.py
│       └── 06_Reports_and_Data_Quality.py
├── scripts/                    # Pipeline scripts
│   ├── prepare_data.py
│   ├── train_models.py
│   └── generate_recommendations.py
├── src/                      # Phase 1-5 source modules
│   ├── __init__.py
│   ├── database.py
│   ├── analytics.py
│   ├── validation.py
│   ├── anomaly_detection.py
│   ├── forecasting.py
│   ├── optimization_features.py
│   ├── optimization_rules.py
│   ├── recommendation_engine.py
│   ├── recommendation_scoring.py
│   └── recommendations.py
├── tests/                      # Phase 7 tests (in progress)
│   ├── test_data_loader.py
│   ├── test_anomaly_detection.py  ⚠️ import path fixed
│   ├── test_validation.py
│   ├── test_forecasting.py
│   ├── test_database.py
│   ├── test_preprocessing.py
│   ├── test_recommendations.py
│   └── integration/            # To be created
├── config/                     # Configuration
│   └── settings.yaml
├── docs/                       # Phase 7 documentation
│   ├── architecture.md          # This file
│   ├── architecture_diagram.mmd  # Mermaid diagram (to be created)
│   ├── deployment.md           # To be created
│   ├── screenshots/            # Screenshot checklist (to be populated)
│   │   └── README.md
│   └── resume_project_summary.md  # To be created
└── .github/                    # CI workflow (to be created)
    └── workflows/
        └── ci.yml
```

### Database Tables

| Table | Key Columns | Row Count |
|-------|-------------|-----------|
| `buildings` | building_id, primary_use, sqft, year_built, occupants | 8 |
| `energy_readings` | building_id, timestamp, electricity_consumption | 140,352 |
| `weather_readings` | timestamp, temperature, humidity, wind_speed, wind_direction, precipitation | ~331,129 |
| `anomaly_results` | building_id, timestamp, anomaly_score, is_anomaly | ~1,500 |
| `forecasts` | building_id, timestamp, actual_consumption, predicted_consumption, model_name, is_future | ~3,500 |
| `recommendations` | building_id, opportunity_type, title, priority, confidence, status | 13 |
| `data_quality_logs` | check_name, table_name, status, message | ~30 |

### Model Artifacts

| Artifact | Format | Contents |
|----------|--------|----------|
| Isolation Forest model | joblib serialization | Trained model with contamination=0.01, n_estimators=100 |
| Forecast models | joblib serialization | Linear Regression, Random Forest, Seasonal Naive, Moving Average |
| Anomaly results | parquet | building_id, anomaly_score, severity, method, timestamp |
| Anomaly events | parquet | event_id, start_timestamp, end_timestamp, duration_hours, max_severity, num_readings |
| Forecasts | parquet | building_id, forecast_timestamp, predicted_consumption, model_name, forecast_horizon |
| Recommendations | SQLite table | building_id, opportunity_type, title, description, recommended_action, supporting_evidence, measured_values, baseline_values, priority, confidence, generated_at, status |

### Input and Output Formats

| Component | Input | Output |
|-----------|-------|--------|
| Data Ingestion | Raw BDG2 electricity.csv, building_metadata.csv | CSVs, SQLite database |
| Anomaly Detection | SQLite energy_readings, config settings | parquet files, database tables |
| Forecasting | SQLite energy_readings, config settings | parquet files, database tables |
| Optimization Rules | SQLite energy_readings, anomaly results, forecasts | 13 recommendations, CSV + markdown |
| Dashboard | SQLite database, optional parquet files | 6 pages of charts, tables, KPIs, CSV downloads |

### Limitations and Assumptions

- **Cost analysis not implemented**: No tariff data available; priority is operational review ranking, not financial savings
- **Confidence is evidence completeness**: Not a calibrated probability
- **Graceful degradation**: Phase 3/4 parquet artifacts (anomaly_results, anomaly_events, forecasts) are optional; system returns empty DataFrames and continues normal operation
- **8-building limit**: Currently configured for BDG2 subset with ≥70% data coverage
- **Hourly frequency assumed**: All feature engineering, rolling windows, and forecast horizons assume hourly data
- **No cost/savings estimates**: Explicitly documented throughout; recommendations are for investigation, not verified energy savings
- **Isolation Forest interpretation**: Negative anomaly scores indicate unusual patterns; severity mapped from score magnitude
- **Forecast evaluation**: MAE/RMSE/MAPE on 20% test set; future 24-hour forecasts are extrapolation, not interpolation
- **Dashboard caching**: `@st.cache_data` with 300s TTL; dashboard state resets on page reload

---

## Architecture Diagram (Mermaid)

```mermaid
graph TD
    %% Nodes
    BDG2[Raw BDG2 Data]\n(https://github.com/buds-lab/building-data-genome-project-2)
    Scripts[Scripts/\nscripts/inspect_data.py\nscripts/prepare_data.py]
    CSVs[Processed CSVs]\n(data/processed/)
    DB[SQLite Database]\n(data/processed/energysense.db)
    Analytics[Analytics Module]\n(src/analytics.py)
    Anomaly[Anomaly Detection]\n(src/anomaly_detection.py)
    Forecast[Forecasting]\n(src/forecasting.py)
    Rules[Optimization Rules]\n(src/optimization_rules.py)
    Scoring[Priority Scoring]\n(src/recommendation_scoring.py)
    Recommendations[Recommendations]\n(src/recommendations.py)
    Dashboard[Streamlit Dashboard]\n(dashboard/app.py)
    
    %% Edges
    BDG2 --> Scripts
    Scripts --> CSVs
    CSVs --> DB
    DB --> Analytics
    DB --> Anomaly
    DB --> Forecast
    DB --> Rules
    Rules --> Scoring
    Scoring --> Recommendations
    Recommendations --> Dashboard
    Analytics --> Dashboard
    Anomaly --> Dashboard
    Forecast --> Dashboard
```