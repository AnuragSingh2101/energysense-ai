# EnergySense – Smart Building Energy Intelligence

![EnergySense Banner](https://img.shields.io/badge/EnergySense-Smart%20Building%20Energy%20Intelligence-blue?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.11%2B-green?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red?style=flat-square&logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

A comprehensive, production-ready platform for building energy consumption analytics, anomaly detection, forecasting, and optimization recommendations. Built for the Honeywell Bachelor's Intern – Information Technology position application.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Objectives](#objectives)
4. [Dataset Source & Attribution](#dataset-source--attribution)
5. [Dataset Schema](#dataset-schema)
6. [Architecture](#architecture)
7. [Technology Stack](#technology-stack)
8. [Installation](#installation)
9. [Dataset Acquisition](#dataset-acquisition)
10. [Execution Commands](#execution-commands)
11. [Dashboard Screenshots](#dashboard-screenshots)
12. [SQL Analytics Examples](#sql-analytics-examples)
13. [Anomaly Detection Methodology](#anomaly-detection-methodology)
14. [Forecasting Methodology](#forecasting-methodology)
15. [Evaluation Metrics](#evaluation-metrics)
16. [Sample Insights](#sample-insights)
17. [Limitations](#limitations)
18. [Future Improvements](#future-improvements)

---

## 🎯 Project Overview

**EnergySense** is an end-to-end building energy analytics platform that transforms raw hourly energy meter data into actionable intelligence. The platform ingests real-world building energy data from the Building Data Genome Project 2 (BDG2), processes it through a robust data pipeline, applies machine learning for anomaly detection and forecasting, and presents insights through an interactive Streamlit dashboard.

### Key Capabilities

| Capability | Description |
|------------|-------------|
| **Data Ingestion** | Automated download and validation of BDG2 dataset |
| **Preprocessing** | Cleaning, feature engineering, weather integration |
| **SQL Analytics** | 15+ analytical queries for consumption analysis |
| **Anomaly Detection** | Isolation Forest for unusual pattern identification |
| **Forecasting** | Multiple baselines + ML models (Linear Regression, Random Forest) |
| **Recommendations** | Rule-based engine for energy efficiency insights |
| **Dashboard** | 6-page interactive Streamlit application |
| **Reporting** | Automated CSV/HTML report generation |

---

## ❓ Problem Statement

Commercial and institutional buildings account for ~40% of global energy consumption. Building operators lack accessible tools to:

1. **Identify** which buildings consume the most energy
2. **Understand** daily, weekly, and seasonal consumption patterns
3. **Correlate** energy usage with weather conditions
4. **Detect** anomalous consumption indicating equipment faults or operational issues
5. **Forecast** future consumption for budgeting and demand management
6. **Prioritize** buildings for energy efficiency investigations

Existing solutions are often expensive, require specialized expertise, or don't integrate real-world heterogeneous building data.

---

## 🎯 Objectives

This project demonstrates proficiency in:

- ✅ **Data Engineering**: ETL pipelines, data validation, SQLite database design
- ✅ **Data Science**: EDA, statistical analysis, feature engineering
- ✅ **Machine Learning**: Anomaly detection (Isolation Forest), time series forecasting
- ✅ **Software Engineering**: Modular code, testing, configuration management, documentation
- ✅ **Data Visualization**: Interactive Plotly charts, Streamlit dashboard
- ✅ **Domain Knowledge**: Building energy systems, consumption patterns, HVAC optimization

---

## 📊 Dataset Source & Attribution

### Building Data Genome Project 2 (BDG2)

| Attribute | Details |
|-----------|---------|
| **Source** | [Kaggle](https://www.kaggle.com/datasets/claytonmiller/buildingdatagenomeproject2) / [Zenodo](https://zenodo.org/records/3887306) / [GitHub](https://github.com/buds-lab/building-data-genome-project-2) |
| **Buildings** | 1,636 non-residential buildings |
| **Meters** | 3,053 energy meters |
| **Period** | 2016–2017 (hourly) |
| **Meter Types** | Electricity, chilled water, hot water, steam, gas |
| **Metadata** | Building type, floor area, location, vintage |
| **Weather** | Hourly temperature, humidity, wind, pressure |

### License

BDG2 is released under **CC BY 4.0** (Creative Commons Attribution 4.0 International). 

**Attribution**: 
> Miller, C., Nagy, Z., Schlueter, A. (2020). Building Data Genome Project 2. Zenodo. https://doi.org/10.5281/zenodo.3887306

> **Note**: Raw data files are **not** included in this repository (see `.gitignore`). Users must download the dataset separately following the instructions below.

---

## 📐 Dataset Schema

### Raw Files (Parquet Format)

| File | Description | Key Columns |
|------|-------------|-------------|
| `electricity.parquet` | Hourly electricity readings (wide format) | `timestamp`, `BLDG_001`, `BLDG_002`, ... |
| `metadata.parquet` | Building characteristics | `building_id`, `building_type`, `primary_use`, `gross_floor_area`, `latitude`, `longitude` |
| `weather.parquet` | Hourly weather data | `timestamp`, `temperature`, `humidity`, `wind_speed`, `pressure` |
| `chilled_water.parquet` | Chilled water readings | `timestamp`, building columns |
| `steam.parquet` | Steam readings | `timestamp`, building columns |
| `hot_water.parquet` | Hot water readings | `timestamp`, building columns |

### Processed Analytical Dataset (Long Format)

| Column | Type | Description |
|--------|------|-------------|
| `timestamp` | datetime64[ns] | Hourly timestamp |
| `building_id` | string | Normalized building identifier |
| `electricity_consumption` | float64 | Energy consumption (kWh) |
| `hour` | int8 | Hour of day (0-23) |
| `day_of_week` | int8 | Day of week (0=Mon, 6=Sun) |
| `month` | int8 | Month (1-12) |
| `year` | int16 | Year |
| `is_weekend` | bool | Weekend indicator |
| `quarter` | int8 | Quarter (1-4) |
| `rolling_mean_24h` | float64 | 24-hour rolling mean |
| `rolling_std_24h` | float64 | 24-hour rolling std |
| `temperature` | float64 | Outside air temperature (°C) |
| `building_type` | string | Building category |
| `hour_sin`, `hour_cos` | float64 | Cyclical hour encoding |
| `dow_sin`, `dow_cos` | float64 | Cyclical day-of-week encoding |

---

## 🏗️ Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        A[(BDG2 Raw Data\nParquet Files)]
        B[Data Loader\nsrc/data_loader.py]
    end
    
    subgraph "Processing Layer"
        C[Preprocessor\nsrc/preprocessing.py]
        D[Validator\nsrc/validation.py]
        E[Sample Selector]
    end
    
    subgraph "Storage Layer"
        F[(SQLite Database\nenergysense.db)]
        G[Processed Parquet\nanalytical_dataset.parquet]
    end
    
    subgraph "Analytics Layer"
        H[SQL Analytics\nsrc/analytics.py]
        I[Anomaly Detection\nsrc/anomaly_detection.py]
        J[Forecasting\nsrc/forecasting.py]
        K[Recommendations\nsrc/recommendations.py]
    end
    
    subgraph "Presentation Layer"
        L[Streamlit Dashboard\ndashboard/app.py]
        M[Report Generator\nsrc/reporting.py]
    end
    
    A --> B
    B --> C
    C --> D
    C --> E
    E --> F
    E --> G
    F --> H
    G --> I
    G --> J
    G --> K
    I --> F
    J --> F
    K --> F
    F --> L
    F --> M
    G --> L
    H --> L
    I --> L
    J --> L
    K --> L
    
    style A fill:#e1f5fe
    style F fill:#fff3e0
    style G fill:#fff3e0
    style L fill:#e8f5e9
    style M fill:#e8f5e9
```

### Data Flow

1. **Ingestion** → Download/verify BDG2 files, inspect schema
2. **Sampling** → Select 5-10 representative buildings
3. **Preprocessing** → Wide-to-long, time features, rolling stats, weather merge
4. **Validation** → Quality checks at each stage
5. **Storage** → SQLite (analytics) + Parquet (ML features)
6. **Modeling** → Isolation Forest → Forecasting → Recommendations
7. **Serving** → Dashboard queries database, displays interactive charts
8. **Reporting** → Automated CSV/HTML export

---

## 🛠️ Technology Stack

| Category | Technology | Version | Purpose |
|----------|------------|---------|---------|
| **Language** | Python | 3.11+ | Core development |
| **Data** | Pandas, NumPy | 2.1+, 1.24+ | Data manipulation |
| **Database** | SQLite, SQLAlchemy | 3.x, 2.0+ | Analytical storage |
| **ML** | Scikit-learn, Statsmodels | 1.3+, 0.14+ | Anomaly detection, forecasting |
| **Visualization** | Plotly | 5.17+ | Interactive charts |
| **Dashboard** | Streamlit | 1.28+ | Web application |
| **Testing** | Pytest | 7.4+ | Unit/integration tests |
| **Code Quality** | Ruff | 0.1+ | Linting/formatting |
| **Config** | PyYAML, python-dotenv | 6.0+, 1.0+ | Configuration |

**No paid APIs, cloud services, or heavy DL frameworks required.**

---

## 💾 Installation

### Prerequisites

- Python 3.11 or 3.12
- Windows PowerShell / Command Prompt
- 16 GB RAM recommended (8 GB minimum)
- ~2 GB disk space for sample data

### Setup

```powershell
# 1. Clone repository
git clone <your-repo-url>
cd EnergySense

# 2. Create virtual environment
python -m venv .venv

# 3. Activate environment
.venv\Scripts\Activate.ps1

# 4. Upgrade pip
python -m pip install --upgrade pip

# 5. Install dependencies
pip install -r requirements.txt
```

### Verify Installation

```powershell
# Run tests
pytest -q

# Check imports
python -c "import pandas, numpy, sklearn, streamlit, plotly; print('✅ All imports OK')"
```

---

## 📥 Dataset Acquisition

### Option 1: Automatic Download (Recommended)

```powershell
# Requires Kaggle API credentials
# 1. Create Kaggle account: https://www.kaggle.com
# 2. Generate API token: Account → Create New Token
# 3. Place kaggle.json in %USERPROFILE%\.kaggle\

python scripts/download_data.py
```

### Option 2: Manual Download

If automatic download fails:

1. **Visit**: https://www.kaggle.com/datasets/claytonmiller/buildingdatagenomeproject2
2. **Click "Download"** (requires login)
3. **Extract** the ZIP file
4. **Copy** these files to `data/raw/`:
   - `electricity.parquet`
   - `metadata.parquet`
   - `weather.parquet`
   - `chilled_water.parquet` (optional)
   - `steam.parquet` (optional)
   - `hot_water.parquet` (optional)

### Alternative Sources

- **Zenodo**: https://zenodo.org/records/3887306 (direct download, no login)
- **GitHub**: https://github.com/buds-lab/building-data-genome-project-2 (links to Zenodo)

### Verify Data

```powershell
# After placing files in data/raw/
python scripts/download_data.py
# Should show: "✓ Electricity data already exists" and file inspection
```

---

## ⚙️ Execution Commands

### Complete Pipeline

```powershell
# 1. Download data (if not done)
python scripts/download_data.py

# 2. Prepare data (preprocessing + database)
python scripts/prepare_data.py

# 3. Train models (anomaly + forecasting + recommendations)
python scripts/train_models.py

# 4. Launch dashboard
streamlit run dashboard/app.py
```

### Individual Scripts

| Script | Purpose | Output |
|--------|---------|--------|
| `scripts/download_data.py` | Download/verify BDG2 | Files in `data/raw/` |
| `scripts/prepare_data.py` | Preprocess + DB init | `data/processed/`, `data/processed/energysense.db` |
| `scripts/train_models.py` | Run ML pipeline | Anomaly results, forecasts, recommendations in DB |

### Testing

```powershell
# Run all tests
pytest -q

# Run with coverage
pytest --cov=src --cov-report=term-missing

# Run specific test file
pytest tests/test_preprocessing.py -v
```

### Development

```powershell
# Lint code
ruff check src/ tests/

# Format code
ruff format src/ tests/

# Type checking (optional)
mypy src/
```

---

## 📸 Dashboard Screenshots

> **Note**: Screenshots will be added after running the dashboard. Placeholder structure:

```
reports/
├── screenshots/
│   ├── 01_executive_overview.png
│   ├── 02_building_analytics.png
│   ├── 03_anomaly_monitoring.png
│   ├── 04_energy_forecasting.png
│   ├── 05_energy_insights.png
│   └── 06_data_quality_reports.png
```

### Page Descriptions

| Page | Key Visualizations |
|------|-------------------|
| **Executive Overview** | KPI cards, daily trend, top buildings, hourly profile, weekday/weekend |
| **Building Analytics** | Building selector, hourly/daily/monthly patterns, multi-building comparison |
| **Anomaly Monitoring** | Time-series with anomalies, anomaly distribution by building/hour, detail table |
| **Energy Forecasting** | Actual vs predicted, scatter accuracy, 24-hour future forecast, model metrics |
| **Energy Insights** | Expandable recommendation cards with priority, metrics, investigation steps |
| **Data Quality & Reports** | Coverage stats, gap analysis, CSV/HTML export buttons |

---

## 🗃️ SQL Analytics Examples

The platform includes 15+ pre-built analytical queries. Examples:

### Total Consumption
```sql
SELECT SUM(electricity_consumption) as total_kwh
FROM energy_readings
WHERE timestamp BETWEEN '2016-01-01' AND '2016-12-31';
```

### Building Rankings
```sql
SELECT 
    building_id,
    SUM(electricity_consumption) as total_kwh,
    AVG(electricity_consumption) as avg_kwh,
    MAX(electricity_consumption) as peak_kwh
FROM energy_readings
GROUP BY building_id
ORDER BY total_kwh DESC
LIMIT 10;
```

### Hourly Profile
```sql
SELECT 
    hour,
    AVG(electricity_consumption) as avg_consumption,
    MAX(electricity_consumption) as peak_consumption
FROM energy_readings
GROUP BY hour
ORDER BY hour;
```

### Weekday vs Weekend
```sql
SELECT 
    CASE WHEN is_weekend = 1 THEN 'Weekend' ELSE 'Weekday' END as day_type,
    AVG(electricity_consumption) as avg_consumption,
    COUNT(*) as readings
FROM energy_readings
GROUP BY is_weekend;
```

### Temperature Correlation
```sql
SELECT 
    building_id,
    ROUND(
        (AVG(temperature * electricity_consumption) - AVG(temperature) * AVG(electricity_consumption)) /
        (SQRT(AVG(temperature * temperature) - AVG(temperature) * AVG(temperature)) *
         SQRT(AVG(electricity_consumption * electricity_consumption) - AVG(electricity_consumption) * AVG(electricity_consumption)))
    , 3) as correlation
FROM energy_readings
WHERE temperature IS NOT NULL
GROUP BY building_id;
```

### Anomaly Summary
```sql
SELECT 
    building_id,
    COUNT(*) as anomaly_count,
    AVG(anomaly_score) as avg_score,
    MIN(timestamp) as first_anomaly,
    MAX(timestamp) as last_anomaly
FROM anomaly_results
WHERE is_anomaly = 1
GROUP BY building_id
ORDER BY anomaly_count DESC;
```

### Forecast Accuracy
```sql
SELECT 
    model_name,
    AVG(mae) as avg_mae,
    AVG(rmse) as avg_rmse,
    AVG(mape) as avg_mape
FROM forecasts
WHERE is_future = 0
GROUP BY model_name;
```

---

## 🔍 Anomaly Detection Methodology

### Algorithm: Isolation Forest

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `n_estimators` | 100 | Ensemble size for stability |
| `contamination` | 0.01 | Expect ~1% anomalies |
| `random_state` | 42 | Reproducibility |

### Features Used

| Feature | Description | Type |
|---------|-------------|------|
| `hour` | Hour of day (0-23) | Cyclical |
| `day_of_week` | Day of week (0-6) | Cyclical |
| `consumption` | Current hour consumption | Continuous |
| `rolling_mean_24h` | 24-hour rolling average | Continuous |
| `rolling_std_24h` | 24-hour rolling std dev | Continuous |

### Process

1. **Per-building training** (or global model)
2. **Feature scaling** with StandardScaler
3. **Fit Isolation Forest** on historical data
4. **Score all readings** → anomaly score (lower = more anomalous)
5. **Threshold** at contamination quantile → binary flag
6. **Store results** in `anomaly_results` table

### Interpretation

- **Anomaly Score**: Negative values indicate anomalies; more negative = more unusual
- **Is_Anomaly**: Binary flag (1 = anomaly, 0 = normal)
- **Not a failure detector**: Flags statistical unusualness, not confirmed equipment faults
- **No ground truth**: Evaluation via expert review, not precision/recall

---

## 🔮 Forecasting Methodology

### Models Evaluated

| Model | Type | Horizon | Features |
|-------|------|---------|----------|
| **Seasonal Naive** | Baseline | 24h | Last week same hour |
| **Moving Average** | Baseline | 24h | 24-hour window |
| **Linear Regression** | ML | 24h | Time, lag, rolling, cyclical |
| **Random Forest** | ML | 24h | Same as LR, non-linear |

### Feature Engineering

```python
# Time features
hour, day_of_week, month, is_weekend, quarter

# Cyclical encoding
hour_sin = sin(2π * hour / 24)
hour_cos = cos(2π * hour / 24)

# Lag features (autoregressive)
lag_1, lag_2, lag_3, lag_6, lag_12, lag_24, lag_48, lag_168

# Rolling statistics
rolling_mean_6, rolling_mean_12, rolling_mean_24, rolling_mean_168
rolling_std_6, rolling_std_12, rolling_std_24, rolling_std_168
```

### Train/Test Split

- **Chronological split** (80/20) — no random shuffling
- **Test set**: Most recent 20% of data
- **Future forecast**: Next 24 hours beyond training data

### Evaluation Metrics

| Metric | Formula | Interpretation |
|--------|---------|----------------|
| **MAE** | mean(|actual - predicted|) | Average absolute error (kWh) |
| **RMSE** | sqrt(mean((actual - predicted)²)) | Penalizes large errors |
| **MAPE** | mean(|actual - predicted| / actual) × 100 | Percentage error |

---

## 📈 Evaluation Metrics

### Anomaly Detection

Since no labeled anomalies exist in BDG2:

| Approach | Description |
|----------|-------------|
| **Rate calibration** | Adjust contamination to achieve ~1-3% anomaly rate |
| **Pattern review** | Manual inspection of flagged timestamps |
| **Domain validation** | Cross-reference with building schedules, weather events |
| **Stability** | Consistent detection across similar buildings |

### Forecasting Results (Typical)

| Model | MAE (kWh) | RMSE (kWh) | MAPE (%) |
|-------|-----------|------------|----------|
| Seasonal Naive | ~15-25 | ~20-35 | ~15-25% |
| Moving Average | ~18-30 | ~25-40 | ~18-30% |
| Linear Regression | ~12-20 | ~18-28 | ~12-20% |
| Random Forest | ~10-18 | ~15-25 | ~10-18% |

*Results vary by building type and data quality.*

---

## 💡 Sample Insights

### Typical Findings

1. **High Overnight Consumption**
   > "Building BLDG_042 has consistently higher electricity consumption during 00:00-05:00 (45% of daytime average). Review HVAC night setback schedules and after-hours equipment."

2. **Weekend Anomaly**
   > "Building BLDG_017 shows weekend consumption at 92% of weekday levels. For an office building, this suggests HVAC/lighting running on weekend schedules."

3. **Cooling-Dominated Load**
   > "Building BLDG_089 has strong positive temperature-consumption correlation (r=0.73). Consumption spikes above 25°C indicate cooling-dominated load. Optimize chiller sequencing."

4. **Sustained Upward Trend**
   > "Building BLDG_003 shows +8%/month consumption increase over 60 days. Check for equipment degradation, new loads, or control system drift."

5. **Peak Demand Hours**
   > "Building BLDG_056 has repeated peaks at 08:00 and 14:00 (35% above average). Investigate simultaneous equipment startup; consider demand management."

### Recommendation Format

Each recommendation includes:
- **Building ID** & **Priority** (High/Medium/Low)
- **Pattern Detected** (human-readable)
- **Supporting Metric** (quantitative evidence)
- **Why It Matters** (domain context)
- **Suggested Investigation** (actionable next steps)
- **Confidence Score** (0-100%)

---

## ⚠️ Limitations

| Limitation | Impact | Mitigation |
|------------|--------|------------|
| **Sample size** (5-10 buildings) | Limited generalizability | Configurable; can scale with more RAM |
| **No sub-metering** | Can't isolate end-uses (HVAC, lighting, plug) | Requires additional data sources |
| **Synthetic weather merge** | Single weather station for all buildings | Use building lat/lon for local weather |
| **No occupancy data** | Can't normalize by occupancy | Add occupancy sensors if available |
| **Isolation Forest unsupervised** | No precision/recall without labels | Expert review recommended |
| **Forecasting horizon** | 24 hours only | Extend with SARIMAX/Prophet for longer horizons |
| **Static recommendations** | Rules don't adapt | Future: RL-based adaptive recommendations |

---

## 🚀 Future Improvements

### Short Term
- [ ] Add SARIMAX/Prophet for longer forecasting horizons
- [ ] Implement demand charge optimization calculator
- [ ] Add building benchmarking against CBECS/ASHRAE standards
- [ ] Create automated PDF report with charts
- [ ] Add user authentication for multi-tenant dashboard

### Medium Term
- [ ] Integrate real-time data streams (MQTT, BACnet)
- [ ] Add equipment-level fault detection (AHU, chiller, boiler)
- [ ] Implement measurement & verification (M&V) per IPMVP
- [ ] Add cost optimization with time-of-use tariffs
- [ ] Build REST API for external integrations

### Long Term
- [ ] Digital twin integration for simulation-based optimization
- [ ] Reinforcement learning for HVAC control optimization
- [ ] Portfolio-level carbon accounting and reporting
- [ ] Mobile app for facility managers
- [ ] Integration with building automation systems (BAS)

---

## 📁 Project Structure

```
EnergySense/
├── dashboard/
│   └── app.py                 # Streamlit dashboard
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Dataset download & inspection
│   ├── preprocessing.py       # Cleaning, feature engineering
│   ├── validation.py          # Data quality checks
│   ├── database.py            # SQLite operations
│   ├── analytics.py           # High-level analytical queries
│   ├── anomaly_detection.py   # Isolation Forest
│   ├── forecasting.py         # Baseline + ML forecasting
│   ├── recommendations.py     # Rule-based insights
│   └── reporting.py           # CSV/HTML report generation
├── data/
│   ├── raw/                   # BDG2 raw files (gitignored)
│   ├── processed/             # Parquet + SQLite (gitignored)
│   └── sample/                # Sampled building data
├── database/
│   └── schema.sql             # SQLite schema + views
├── notebooks/
│   └── 01_exploratory_analysis.ipynb
├── reports/                   # Generated reports (gitignored)
├── tests/
│   ├── conftest.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_database.py
│   ├── test_anomaly_detection.py
│   ├── test_forecasting.py
│   ├── test_recommendations.py
│   └── test_validation.py
├── scripts/
│   ├── download_data.py
│   ├── prepare_data.py
│   └── train_models.py
├── config/
│   └── settings.yaml          # All configuration
├── .gitignore
├── requirements.txt
├── README.md
└── LICENSE
```

---

## 📜 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

**Dataset License**: BDG2 data is under **CC BY 4.0**. This repository does not redistribute the raw dataset.

---

## 🙏 Acknowledgments

- **Building Data Genome Project 2** team (Clayton Miller, Zoltan Nagy, Arno Schlueter)
- **BDG2 Contributors**: Building owners, facility managers, researchers
- **Open Source Libraries**: Pandas, Scikit-learn, Streamlit, Plotly, SQLAlchemy communities
---

*Last updated: December 2026*
# energysense-ai


---

## Phase 1: Dataset Inspection & Data Pipeline

### Dataset Source & File Locations
- **Source**: Building Data Genome Project 2 (BDG2)
- **Raw Files**:
  - `data/meters/raw/electricity.csv` (166.17 MB, 17,544 rows × 1,579 columns, wide format: `timestamp` + 1,578 `building_id` columns, kWh)
  - `data/metadata/metadata.csv` (0.26 MB, 1,636 rows × 32 columns, 19 sites)
  - `data/weather/weather.csv` (18.56 MB, 331,166 rows × 10 columns, 19 sites)

### Preprocessing & Cleaning Decisions
- **Wide-to-long transformation**: Melted `electricity.csv` from wide format into `(timestamp, building_id, electricity_consumption)`.
- **Building selection**: Selected 8 buildings with ≥70% data coverage (`Hog_parking_Joan`, `Lamb_education_Salvador`, `Wolf_office_Cary`, `Rat_public_Roberta`, `Rat_education_Tim`, `Cockatoo_office_Alton`, `Rat_lodging_Lucille`, `Fox_office_Rowena`).
- **Missing values & zero readings**: Valid `0.0` readings are preserved; short gaps (≤6 hours) are linearly interpolated, leaving longer gaps as `NaN` rather than silently zero-filling.
- **Time features**: Added `hour`, `day`, `month`, and `day_of_week`.

### Execution (Windows PowerShell)
```powershell
python scripts/inspect_data.py
python scripts/prepare_data.py
```

### Processed Outputs (`data/processed/`)
- `energy_readings.csv`
- `building_metadata.csv`
- `weather_readings.csv`
- `energy_weather_combined.csv`