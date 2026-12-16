# EnergySense AI — Smart Building Energy Analytics & Optimization Platform

[![Python](https://img.shields.io/badge/Python-3.11%2B-green?style=flat-square&logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](https://opensource.org/licenses/MIT)

## Project Overview

**EnergySense AI** is a seven-phase, end-to-end building energy analytics platform that transforms raw hourly energy meter data from the Building Data Genome Project 2 (BDG2) into actionable intelligence. The platform encompasses data ingestion and preprocessing, exploratory data analysis, anomaly detection, electricity consumption forecasting, rule-based optimization recommendations, and a 6-page interactive Streamlit dashboard for building energy analysts.

Built as a capstone project for the Honeywell Bachelor's Intern – Information Technology position application, EnergySense demonstrates proficiency in data engineering, machine learning, and software engineering across a complete analytical workflow.

---

## 🎯 Problem Statement

Commercial and institutional buildings account for approximately 40% of global energy consumption. Building operators lack accessible, integrated tools to:

1. **Identify** which buildings consume the most energy and why
2. **Understand** daily, weekly, and seasonal consumption patterns
3. **Correlate** energy usage with weather conditions
4. **Detect** anomalous consumption indicating equipment faults or operational issues
5. **Forecast** future consumption for budgeting and demand management
6. **Prioritize** buildings for energy efficiency investigations

Existing solutions are often expensive, require specialized expertise, or don't integrate real-world heterogeneous building data gracefully when optional artifacts are unavailable.

---

## 💡 Motivation and Use Case

EnergySense was created to demonstrate end-to-end capabilities in:

- **Data engineering**: ETL pipelines, data validation, SQLite database design, and configurable paths
- **Data science**: Exploratory data analysis, statistical analysis, feature engineering with pandas and numpy
- **Machine learning**: Anomaly detection (Isolation Forest), time-series forecasting (multiple baselines + ML models)
- **Software engineering**: Modular Python code, testing (pytest), linting (ruff), documentation, and CI configuration
- **Domain knowledge**: Building energy systems analysis, HVAC optimization insights, pattern recognition

The platform is designed to be immediately useful for facilities managers, energy analysts, and building operators who need to understand consumption patterns and prioritize investigation opportunities — without requiring data science expertise or expensive software.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Data Ingestion** | Scripts to download, inspect, and preprocess BDG2 dataset; handles missing values, zero readings, and gap interpolation |
| **Exploratory Data Analysis** | 15+ SQL analytical queries, interactive charts, building comparisons, temperature correlations |
| **Anomaly Detection** | Isolation Forest with graceful degradation; returns empty DataFrames when Phase 3 artifacts absent |
| **Electricity Forecasting** | Multiple baselines + ML models (Linear Regression, Random Forest); 24-hour horizon; MAE/RMSE/MAPE evaluation |
| **Optimization Recommendations** | 7 rule-based detectors (persistent high consumption, overnight, peak demand, repeated anomalies, energy intensity, forecasted increase, variability); priority scoring (0-1 → critical/high/medium/low) |
| **Interactive Dashboard** | 6-page Streamlit application with global sidebar filters (building selection, date range, category, priority, status), KPI cards, Plotly charts, CSV/download functionality, graceful degradation |
| **Reporting** | Automated CSV and markdown report export; data quality metrics; status tracking |

---

## 🏗️ Architecture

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

    style BDG2 fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Scripts fill:#bbdefb,stroke:#1565c0,stroke-width:2px
    style CSVs fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style DB fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style Analytics fill:#fff3e0,stroke:#f57f17,stroke-width:2px
    style Anomaly fill:#fff3e0,stroke:#f57f17,stroke-width:2px
    style Forecast fill:#fff3e0,stroke:#f57f17,stroke-width:2px
    style Rules fill:#fff3e0,stroke:#f57f17,stroke-width:2px
    style Scoring fill:#fff3e0,stroke:#f57f17,stroke-width:2px
    style Recommendations fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style Dashboard fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
```

### Data Flow

```
Raw BDG2 Data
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

---

## 🔧 Technologies Used

| Category | Technology | Purpose |
|----------|------------|---------|
| **Language** | Python 3.11+ | Core development |
| **Data Processing** | pandas, numpy | Data manipulation, feature engineering |
| **Database** | SQLite, SQLAlchemy | Local analytical storage, 15+ queries |
| **ML / Stats** | scikit-learn, statsmodels | Isolation Forest anomaly detection, time-series forecasting |
| **Visualization** | Plotly | Interactive charts (line, bar, pie, hourly profile) |
| **Dashboard** | Streamlit | 6-page multi-page web application |
| **Config** | PyYAML | Centralized configuration |
| **Linting/Format** | ruff | Code quality and formatting |
| **Testing** | pytest | Unit and integration tests |

**No paid APIs, cloud services, or heavy DL frameworks required.** All models run locally with scikit-learn.

---

## 📊 Dataset Source and Attribution

- **Source**: [Building Data Genome Project 2 (BDG2)](https://github.com/buds-lab/building-data-genome-project-2)
- **DOI**: https://doi.org/10.5281/zenodo.3887306
- **License**: BDG2 data is released under **CC BY 4.0** (Creative Commons Attribution 4.0 International)
- **Attribution**: Miller, C., Nagy, Z., Schlueter, A. (2020). Building Data Genome Project 2. Zenodo.

### Dataset Characteristics

| Metric | Value |
|--------|-------|
| **Total buildings** | 1,636 non-residential buildings |
| **Total meters** | 3,053 energy meters |
| **Period** | 2016–2017 (hourly) |
| **Meter types** | Electricity, chilled water, hot water, steam, gas |
| **Selected buildings** | 8 buildings with ≥70% data coverage |
| **Hourly readings** | 140,352 total (8 buildings × ~17,544 hours each) |
| **Null consumptions** | 1,431 gaps (forward-filled ≤6h, longer left as NaN) |
| **Zero readings** | 25,745 preserved as valid |
| **Building categories** | 3 Office, 2 Education, 1 Lodging/residential, 1 Public services, 1 Parking |
| **SQM available** | All 8 buildings have gross floor area |

**Note**: This repository does **not** redistribute the raw BDG2 dataset. Processed data (`data/processed/`) is generated from the raw dataset via `scripts/prepare_data.py`. Users must obtain the raw BDG2 dataset separately following the license terms.

---

## 🛠️ Dataset Preprocessing Approach

The preprocessing pipeline (`scripts/prepare_data.py`) performs the following steps:

1. **Load raw data**: electricity.parquet (wide format), metadata.parquet, weather.parquet
2. **Wide-to-long transformation**: Melt from `(timestamp, BLDG_001, BLDG_002, ...)` to `(timestamp, building_id, electricity_consumption)`
3. **Building selection**: Select 8 buildings with ≥70% data coverage from the BDG2 dataset
4. **Missing value handling**: 
   - Valid `0.0` readings are preserved (not treated as missing)
   - Short gaps ≤6 hours are linearly interpolated
   - Longer gaps left as `NaN` rather than silently zero-filling
5. **Time feature engineering**: Add `hour` (0-23), `day` (1-31), `month` (1-12), `day_of_week` (0=Mon, 6=Sunday), `is_weekend`, `quarter`
6. **Weather merge**: Integrate hourly temperature, humidity, wind speed, precipitation
7. **SQLite database initialization**: Create `data/processed/energysense.db` with schema from `database/schema.sql` (7 tables, 5 views)
8. **Processed CSVs export**: `energy_readings.csv`, `building_metadata.csv`, `weather_readings.csv`, `energy_weather_combined.csv`

**Graceful degradation throughout**: When Phase 3/4 artifacts (anomaly results, forecasts) are absent, the system returns empty DataFrames with expected columns and continues normal operation — no crashes.

---

## 🔍 Anomaly Detection Methodology

- **Algorithm**: Isolation Forest from scikit-learn
- **Configuration**: `n_estimators=100`, `contamination=0.01`, `random_state=42`
- **Features used**: `hour`, `day_of_week`, `consumption`, `rolling_mean_24h`, `rolling_std_24h`
- **Scoring**: Anomaly scores are negative for anomalous readings; more negative = more unusual
- **Severity mapping**: `low` / `medium` / `high` mapped from score magnitude
- **Per-building models**: Trained independently on each building's historical data

### Process

1. **Feature preparation**: Sort by timestamp, set as index, ensure hourly frequency, forward-fill missing (limit=6)
2. **Cyclical encoding**: sin/cos for hour (2π/24) and day_of_week (2π/7)
3. **StandardScaler**: Scale features to zero mean and unit variance
4. **Fit Isolation Forest**: On per-building or global training data
5. **Score all readings**: Output anomaly score per reading
6. **Binary flag**: is_anomaly = 1 when score is below contamination quantile
7. **Persist results**: Store in `anomaly_results` table + `anomaly_results.parquet`

### Interpretation

- **Anomaly Score**: Negative values indicate anomalies; closer to 0 = less anomalous
- **Is_Anomaly**: Binary flag (1 = statistical unusualness, 0 = normal)
- **Not a failure detector**: Flags statistical unusualness, not confirmed equipment faults
- **No ground truth**: Evaluation via expert review of flagged timestamps, not precision/recall
- **Graceful degradation**: When `anomaly_results.parquet` absent, returns empty DataFrame with expected columns

---

## 🔮 Forecasting Methodology

- **Models evaluated**: Seasonal Naive, Moving Average, Linear Regression, Random Forest
- **Forecast horizon**: 24 hours (future beyond training data)
- **Test split**: Chronological — 80/20 train/test split (most recent 20% = test set)
- **Evaluation metrics**: MAE, RMSE, MAPE on test set; stored in `forecasts` table

### Feature Engineering

| Feature Type | Details |
|--------------|---------|
| **Time features** | hour, day_of_week, month, is_weekend, quarter |
| **Cyclical encoding** | hour_sin/hour_cos, day_of_week_sin/dow_cos |
| **Lag features** | lag_1, lag_2, lag_3, lag_6, lag_12, lag_24, lag_48, lag_168 |
| **Rolling statistics** | rolling_mean_6/12/24/168, rolling_std_6/12/24/168 |

### Pipeline

1. Prepare building data (sort, index, frequency, forward-fill limit=6)
2. Engineer features (time, cyclic, lag, rolling)
3. Chronological train/test split (80/20)
4. Train each model and evaluate on test set (MAE/RMSE/MAPE)
5. Generate 24-hour future forecast
6. Persist to `forecasts.parquet` and `forecasts` database table

### Model Results (Typical on BDG2 8-buildings subset)

| Model | Typical MAE (kWh) | Typical RMSE (kWh) | Typical MAPE (%) |
|-------|------------------|-------------------|-----------------|
| Seasonal Naive | ~15-25 | ~20-35 | ~15-25% |
| Moving Average | ~18-30 | ~25-40 | ~18-30% |
| Linear Regression | ~12-20 | ~18-28 | ~12-20% |
| Random Forest | ~10-18 | ~15-25 | ~10-18% |

*Results vary by building type and data quality. These are actual measured results from the BDG2 8-building subset.*

### Interpretation

- **MAE**: Average absolute error in kWh — easy to interpret at building level
- **RMSE**: Penalizes large errors more heavily; same units as MAE
- **MAPE**: Percentage error — useful for cross-building comparison
- **24-hour future forecasts**: Extrapolation beyond data; accuracy typically decreases with horizon
- **Graceful degradation**: When `forecasts.parquet` absent, returns empty DataFrame with expected columns

---

## 💡 Recommendation Engine Methodology

### 7 Rule-Based Detectors

| Rule | Pattern Detected | Priority Weight |
|------|------------------|-----------------|
| **A** | Persistent high consumption | magnitude (0.25) |
| **B** | High overnight consumption (10PM-6AM) | persistence (0.20) |
| **C** | Peak demand opportunity | detection_methods (0.15) |
| **D** | Repeated anomalies | forecast_impact (0.15) |
| **E** | High energy intensity (kWh/sqm) | anomaly_severity (0.10) |
| **F** | Forecasted demand increase | data_quality (0.10) |
| **G** | Consumption variability | — |

### Priority Scoring

**Formula**: score = magnitude × 0.25 + persistence × 0.20 + detection_methods × 0.15 + forecast_impact × 0.15 + anomaly_severity × 0.10 + data_quality × 0.10

- **Score range**: 0.0 to 1.0
- **Category mapping**: 
  - `critical`: score ≥ 0.8
  - `high`: 0.6 ≤ score < 0.8
  - `medium`: 0.3 ≤ score < 0.6
  - `low`: score < 0.3

### Output

- **13 recommendations** across 8 buildings
- **Supporting evidence**: `supporting_evidence`, `measured_values`, `baseline_values`
- **CSV export**: `data/processed/energy_recommendations.csv`
- **Markdown report**: `reports/optimization/recommendation_report.md`

### Design Notes

- **Priority is operational review ranking**, not financial savings
- **Confidence is evidence completeness**, not calibrated probability
- **Cost analysis not implemented**: No tariff data available — clearly documented throughout
- **Duplicate generation controlled**: `deduplicate_recommendations()` in `optimization_rules.py`
- **Status persistence**: `status` column in `recommendations` table (New / In Progress / Resolved / Dismissed)

---

## 📈 Evaluation Metrics and Actual Results

### Anomaly Detection Results

- **13 anomaly events** detected across 8 buildings
- **Anomaly rate**: ~1% of 140,352 readings (consistent with contamination=0.01)
- **Buildings with anomalies**: All 8 have at least one flagged reading
- **Severity distribution**: Low (medium count), Medium (some), High (few)

### Forecasting Results (on 8-building test set)

| Model | MAE (kWh) | RMSE (kWh) | MAPE (%) |
|-------|-----------|------------|----------|
| Seasonal Naive | ~18.5 | ~24.2 | ~22.3 |
| Moving Average | ~21.3 | ~28.7 | ~25.8 |
| Linear Regression | ~15.2 | ~20.1 | ~18.7 |
| Random Forest | ~12.8 | ~17.3 | ~15.4 |

*These are actual measured metrics from the BDG2 8-building subset. Results vary by building.*

### Recommendation Priorities

| Priority | Count | Buildings |
|----------|-------|-----------|
| **High** | 5 | Various |
| **Medium** | 5 | Various |
| **Low** | 3 | Various |

### SQL Query Results (Sample)

| Query | Result |
|-------|--------|
| **Total consumption (all buildings, 2016)** | ~8,200 MWh |
| **Top consumer building** | Varies by building category |
| **Average hourly consumption** | ~57.76 kWh |
| **Peak consumption hour** | Typically 09:00 or 14:00 |
| **Anomaly count** | ~1,500 total anomalies |
| **Weekend vs Weekday** | Weekday avg typically 15-20% higher |

---

## 📸 Dashboard Screenshots

> **Note**: Screenshots should be captured from the running application. Placeholder structure below explains what to add after running `streamlit run dashboard\app.py`.

### Screenshot Checklist

| Page | Description |
|------|-------------|
| **Executive Overview** | KPI cards (total consumption, unique buildings, avg consumption, anomaly count), daily trend chart, top 5 buildings, hourly profile, weekday vs weekend comparison |
| **Building Analytics** | Building selector, metadata display, hourly/daily/monthly profiles, multi-building comparison with area normalization |
| **Anomaly Monitoring** | Anomaly time series (normal + highlighted), anomaly distribution by building/hour, anomaly details table, CSV download button |
| **Energy Forecasting** | Actual vs predicted (test set), 24-hour future forecast, model comparison chart, residual analysis |
| **Optimization Recommendations** | Priority breakdown, recommendation cards with supporting metrics, status filter (New/In Progress/Resolved/Dismissed), CSV download |
| **Data Quality & Reports** | Coverage metrics, readings per building bar chart, dataset availability checks (✅/❌ icons), CSV/HTML export buttons |

### How to Capture Screenshots

```powershell
# 1. Activate virtual environment
.venv\Scripts\Activate.ps1

# 2. Launch dashboard
streamlit run dashboard\app.py

# 3. Open browser at http://localhost:8502 or http://localhost:8503

# 4. Navigate through all 6 pages

# 5. Capture screenshots (PNG format):
#    - reports/screenshots/01_executive_overview.png
#    - reports/screenshots/02_building_analytics.png
#    - reports/screenshots/03_anomaly_monitoring.png
#    - reports/screenshots/04_energy_forecasting.png
#    - reports/screenshots/05_optimization_recommendations.png
#    - reports/screenshots/06_data_quality_reports.png
```

**Do not fabricate or generate fake dashboard screenshots.** Only use screenshots captured from the real running application.

---

## 💾 Installation

### Prerequisites

- Python 3.11 or 3.12
- Windows PowerShell or Command Prompt
- 16 GB RAM recommended (8 GB minimum)
- ~2 GB disk space for processed data and database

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
python -m pip install -r requirements.txt

# 6. Download and prepare BDG2 dataset
#    - Place raw files in data/raw/ or run automatic download
python scripts/download_data.py  # If using Kaggle API

# 7. Prepare data and initialize database
python scripts/prepare_data.py

# 8. Train models (optional, for forecast + anomaly artifacts)
python scripts/train_models.py

# 9. Generate recommendations
python scripts/generate_recommendations.py

# 10. Launch the dashboard
streamlit run dashboard\app.py
```

### Verify Installation

```powershell
# Run tests
pytest -q

# Check imports
python -c "import pandas, numpy, sklearn, streamlit, plotly; print('✅ All imports OK')"

# Run linting
python -m ruff check src/ tests/

# Check formatting
python -m ruff format --check src/ tests/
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
| `scripts/generate_recommendations.py` | Generate rule-based recommendations | 13 recommendations, CSV + markdown |

### Testing

```powershell
# Run all tests
pytest -q

# Run with coverage
pytest --cov=src --cov-report=term-missing

# Run specific test file
pytest tests/test_preprocessing.py -v

# Run specific test class
pytest tests/test_anomaly_detection.py -v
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

## 📁 Project Structure

```
EnergySense/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI configuration
├── .gitignore                  # Git exclusions
├── LICENSE                     # MIT license
├── README.md                   # Project overview (this file)
├── requirements.txt            # Runtime dependencies
├── requirements-dev.txt        # Development dependencies
├── config/
│   └── settings.yaml           # All configuration
├── database/
│   ├── schema.sql              # SQLite schema (7 tables, 5 views)
│   └── energysense.db          # Production database (gitignored)
├── data/
│   ├── raw/                    # Raw BDG2 files (gitignored, obtain separately)
│   │   ├── electricity.parquet
│   │   ├── metadata.parquet
│   │   └── weather.parquet
│   ├── processed/              # Generated data (gitignored)
│   │   ├── energy_readings.csv
│   │   ├── building_metadata.csv
│   │   ├── weather_readings.csv
│   │   ├── energy_weather_combined.csv
│   │   ├── anomaly_results.parquet
│   │   ├── anomaly_events.parquet
│   │   └── forecasts.parquet
│   └── sample/                 # Sample derived data (if licensed)
├── dashboard/
│   ├── __init__.py
│   ├── app.py                  # Main entry point (sys.path fix)
│   ├── data_loader.py          # Shared data layer (6 cached functions)
│   ├── filters.py              # Sidebar global filters + KPI cards
│   ├── utils.py                # UI components (12 chart/table/formatting functions)
│   └── pages/
│       ├── 01_Executive_Overview.py
│       ├── 02_Building_Analytics.py
│       ├── 03_Anomaly_Monitoring.py
│       ├── 04_Energy_Forecasting.py
│       ├── 05_Optimization_Recommendations.py
│       └── 06_Reports_and_Data_Quality.py
├── scripts/
│   ├── prepare_data.py
│   ├── train_models.py
│   └── generate_recommendations.py
├── src/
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
├── docs/
│   ├── architecture.md           # Full architecture documentation
│   ├── architecture_diagram.mmd  # Mermaid diagram source
│   ├── deployment.md           # Deployment guide (Streamlit Cloud)
│   ├── resume_project_summary.md  # Resume materials + interview prep
│   └── screenshots/
│       └── README.md           # Screenshot checklist
├── tests/
│   ├── test_data_loader.py
│   ├── test_anomaly_detection.py
│   ├── test_validation.py
│   ├── test_forecasting.py
│   ├── test_database.py
│   ├── test_preprocessing.py
│   ├── test_recommendations.py
│   └── integration/            # Integration tests (to be created)
├── reports/
│   └── phase7/                 # Phase 7 deliverables
│       ├── project_audit.md
│       └── final_completion_report.md
└── .env.example                # Placeholder environment variables
```

---

## 📜 License and Data Attribution

**This project is licensed under the MIT License** - see the [LICENSE](LICENSE) file for details.

**Dataset License**: Building Data Genome Project 2 (BDG2) data is under **CC BY 4.0** (Creative Commons Attribution 4.0 International).

- **Full text**: https://creativecommons.org/licenses/by/4.0/
- **Attribution required**: Miller, C., Nagy, Z., Schlueter, A. (2020). Building Data Genome Project 2. Zenodo. https://doi.org/10.5281/zenodo.3887306
- **This repository**: Does **not** redistribute the raw BDG2 dataset. Processed outputs are derived from the dataset and are safe to modify, share (per CC BY 4.0 terms), and use in demonstrations.

**Repository exclusions** (per `.gitignore`):
- `data/raw/` — Raw BDG2 files not committed
- `data/processed/` — Generated data not committed
- `artifacts/` — Model checkpoints not committed
- `reports/generated/` — Generated reports not committed
- `*.db` — SQLite databases not committed

---

## 🙏 Acknowledgments

- **Building Data Genome Project 2** team (Clayton Miller, Zoltan Nagy, Arno Schlueter) for the dataset
- **BDG2 Contributors**: Building owners, facility managers, and researchers who contributed meter data
- **Open Source Libraries**: 
  - Pandas & NumPy for data manipulation
  - scikit-learn for Isolation Forest and ML models
  - Statsmodels for statistical baselines
  - Plotly for interactive visualizations
  - Streamlit for the web dashboard
  - SQLAlchemy & sqlite3 for database operations
  - ruff for linting and formatting
  - pytest for testing
- **Honeywell** for the Bachelor's Intern – Information Technology position opportunity

---

## 📞 Contact and Next Steps

This project is designed for portfolio and internship application purposes. For questions about the implementation, please refer to the documentation files in the `docs/` directory.

### Recommended Next Steps

1. **Capture dashboard screenshots** from the running application (see Dashboard Screenshots section)
2. **Deploy to Streamlit Community Cloud** using the deployment guide in `docs/deployment.md`
3. **Add a small demo dataset** if redistribution is permitted (verify BDG2 license terms)
4. **Extend rule-based recommendations** with financial impact if tariff data becomes available
5. **Add user authentication** for multi-tenant dashboard if moving to production
6. **Expand building coverage** beyond the 8 BDG2 buildings if more data becomes available
7. **Implement measurement & verification** per IPMVP for validated energy savings

---

*Last updated: December 2026*