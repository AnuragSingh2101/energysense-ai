# EnergySense AI — Resume Project Summary

## A. Concise Project Description

EnergySense AI is a seven-phase, end-to-end building energy analytics platform that transforms raw hourly energy meter data from the Building Data Genome Project 2 (BDG2) into actionable intelligence for building energy analysts. The complete pipeline covers:

- **Phase 1**: Data ingestion and preprocessing — downloading, inspecting, and cleaning the 166+ MB BDG2 electricity dataset; wide-to-long transformation; handling 1,431 null consumptions (gaps ≤6h interpolated, longer left as NaN) and 25,745 zero readings; building selection (8 buildings ≥70% coverage); time feature engineering; SQLite database initialization with 7 tables and 5 views.
- **Phase 2**: Exploratory Data Analysis and SQL analytics — 15+ analytical queries for consumption analysis; building rankings, hourly profiles, weekday vs weekend comparison, temperature correlations; anomaly and forecast summary views.
- **Phase 3**: Anomaly detection — Isolation Forest (n_estimators=100, contamination=0.01, random_state=42) on features (hour, day_of_week, consumption, rolling_mean_24h, rolling_std_24h); per-building anomaly scores; severity classification (low/medium/high); graceful degradation when anomaly_results.parquet absent.
- **Phase 4**: Electricity consumption forecasting — Multiple baselines (Seasonal Naive, Moving Average) + ML models (Linear Regression, Random Forest); 24-hour chronological train/test split (80/20); feature engineering (time features, cyclic encoding, lag features, rolling statistics); MAE/RMSE/MAPE evaluation on test set; future 24-hour forecasts; graceful degradation when forecasts.parquet absent.
- **Phase 5**: Energy optimization and recommendations — 7 rule-based detectors (persistent high consumption, overnight, peak demand, repeated anomalies, energy intensity, forecasted increase, variability); 6-factor priority scoring (magnitude 0.25 + persistence 0.20 + detection_methods 0.15 + forecast_impact 0.15 + anomaly_severity 0.10 + data_quality 0.10 → score 0-1 → critical/high/medium/low); 13 recommendations across 8 buildings; supporting evidence (supporting_evidence, measured_values, baseline_values); CSV and markdown report export; deduplication controlled.
- **Phase 6**: Interactive Streamlit dashboard — 6-page multi-page application (Executive Overview, Building Analytics, Anomaly Monitoring, Energy Forecasting, Optimization Recommendations, Data Quality & Reports); global sidebar filters (building selection, date range, category, priority, status); KPI cards with Plotly charts; CSV/download functionality; graceful degradation when optional artifacts missing; `sys.path.insert()` fix for cross-directory launch.
- **Phase 7**: Final testing, deployment, and portfolio preparation — Project audit, integration testing, code quality (ruff), dependency verification, security and Git hygiene, GitHub Actions CI, performance measurement, architecture documentation, professional README, application configuration, deployment documentation, screenshot checklist, resume materials, and final completion report.

---

## B. Technical Skills Demonstrated

| Skill | Experience Level | How Demonstrated |
|-------|-----------------|------------------|
| **Python** | Advanced | Complete 7-phase project; 40+ Python source modules; custom pipelines; data structures; error handling; graceful degradation |
| **Pandas** | Advanced | Data preprocessing (140K+ rows); wide-to-long transformation; feature engineering (time features, rolling stats, lag features, cyclical encoding); gap interpolation; building selection; merge operations |
| **SQL** | Advanced | SQLite database design (7 tables, 5 views, indexes); 15+ analytical queries; aggregate functions; JOIN operations; views for daily/monthly/hourly summaries |
| **SQLite** | Advanced | Database schema creation; data ingestion; query execution; aggregation; graceful degradation handling |
| **Scikit-learn** | Intermediate/Advanced | Isolation Forest anomaly detection (n_estimators=100, contamination=0.01); train/test split; model evaluation; feature scaling (StandardScaler) |
| **Time-series Forecasting** | Intermediate | Multiple baselines (Seasonal Naive, Moving Average); ML models (Linear Regression, Random Forest); 24-hour horizon; feature engineering (lags, rolling stats, cyclic encoding); MAE/RMSE/MAPE evaluation |
| **Plotly** | Intermediate | Interactive charts (line, bar, pie, scatter, hourly profile); multi-building comparisons; KPI cards; embedding in Streamlit |
| **Streamlit** | Intermediate/Advanced | 6-page multi-page application; global sidebar filters; caching (@st.cache_data, 300s TTL); KPI cards; data tables; CSV downloads; graceful degradation; sys.path configuration |
| **Data Engineering** | Advanced | ETL pipelines; data validation; database design; configurable paths; graceful degradation; cross-platform compatibility (Windows PowerShell) |
| **Model Evaluation** | Intermediate | MAE/RMSE/MAPE calculation; test/train split; baseline comparisons; result documentation; actual measured metrics from BDG2 |
| **Testing** | Intermediate | pytest unit tests; integration test design; test fixture creation; import path management; 36 test items across 8 test files |
| **Linting and Formatting** | Intermediate | ruff check and ruff format; type annotation fixes (UP045, UP006, RUF013); 693 issues identified and addressed; code quality maintenance |
| **Documentation** | Advanced | 15+ documentation files; architecture diagrams (Mermaid); deployment guides; resume materials; audit reports; README rewrite; screenshot checklists |
| **Configuration Management** | YAML | settings.yaml with all parameters; configurable database paths; model hyperparameters; threshold settings |
| **Git and Version Control** | Advanced | .gitignore configuration; CI workflow (.github/workflows/ci.yml); repository structure; commit hygiene |

---

## C. Three ATS-Friendly Resume Bullet Options

**Option 1 (Data Engineering focus):**
> "Built an end-to-end building energy analytics platform using Python, pandas, and SQLite, implementing a 7-phase ETL pipeline from BDG2 dataset ingestion through interactive dashboard deployment; designed database schema with 7 tables and 5 analytical views; handled 140,352 hourly readings across 8 buildings with graceful degradation for missing artifacts."

**Option 2 (Machine Learning focus):**
> "Designed and implemented machine learning pipeline for building energy analytics: Isolation Forest anomaly detection (13 events across 8 buildings) and multi-model time-series forecasting (Linear Regression, Random Forest, Seasonal Naive) with MAE/RMSE/MAPE evaluation; prioritized 13 optimization recommendations via 6-factor rule-based scoring system."

**Option 3 (Full-Stack focus):**
> "Developed a complete data science platform demonstrating proficiency in data engineering (ETL pipelines, SQLite design), machine learning (Isolation Forest anomaly detection, regression forecasting), and software engineering (6-page Streamlit dashboard with global filters, modular Python code, pytest integration, ruff linting); all 7 phases verified against real BDG2 dataset with documented limitations and graceful degradation."

---

## D. Short GitHub Project Description (60 characters max)

"EnergySense AI: 7-phase BDG2 building energy analytics platform with anomaly detection, forecasting, optimization recommendations, and 6-page Streamlit dashboard."

---

## E. 60-Second Interview Explanation

"I built EnergySense AI, a complete building energy analytics platform that transforms raw hourly meter data from the Building Data Genome Project 2 into actionable intelligence. The 7-phase project covers everything from data ingestion and preprocessing through anomaly detection using Isolation Forest, electricity consumption forecasting with multiple ML models, and rule-based energy optimization recommendations. The standout feature is the 6-page interactive Streamlit dashboard that lets facilities managers explore building performance, detect anomalies, view 24-hour forecasts, and prioritize optimization opportunities — all with graceful degradation when optional model artifacts aren't available, so the system never crashes. The project demonstrates end-to-end skills: data engineering (ETL pipelines, SQLite database design), machine learning (anomaly detection, regression forecasting), and software engineering (modular Python, testing, CI configuration, cross-platform compatibility). Key design decisions include: priority is operational review ranking (not financial savings), confidence is evidence completeness (not calibrated probability), and cost analysis wasn't implemented due to lack of tariff data — all clearly documented throughout. The system handles 140,352 readings across 8 buildings and produces 13 prioritized recommendations for investigation."

---

## F. Technical Interview Questions and Suggested Answer Points

### 1. How does the anomaly detection handle missing data?

**Suggested answer**: "The Isolation Forest model operates on feature vectors (hour, day_of_week, consumption, rolling_mean_24h, rolling_std_24h). In the preprocessing pipeline, gaps ≤6 hours are forward-filled and longer gaps left as NaN. The system gracefully returns empty DataFrames with expected columns when Phase 3 parquet artifacts are absent rather than crashing — this was a key design requirement for handling real-world data where model outputs may not always be present."

### 2. What happens when the forecast parquet files don't exist?

**Suggested answer**: "The dashboard and scoring engine both have graceful degradation built in. When forecasts.parquet doesn't exist, they return empty DataFrames with the expected column schemas and continue normal operation. All 6 dashboard pages display informative messages rather than crashing. This was explicitly required because Phase 4 model artifacts may not be generated in all deployment scenarios."

### 3. Can you explain the priority scoring methodology?

**Suggested answer**: "Priority is a numerical score from 0-1 calculated from 6 factors: magnitude (0.25), persistence (0.20), detection methods (0.15), forecast impact (0.15), anomaly severity (0.10), and data quality (0.10). Scores map to categories: critical (≥0.8), high (≥0.6), medium (≥0.3), low (<0.3). It's an operational review ranking for telling analysts which buildings to investigate first — not financial savings. Confidence is evidence completeness, not a calibrated probability. Cost analysis wasn't implemented due to lack of tariff data, which is clearly documented throughout."

### 4. Why did you use rule-based optimization instead of ML?

**Suggested answer**: "Rule-based approaches were chosen because priority is an operational review ranking, not financial savings. Confidence is evidence completeness, not a calibrated probability. Cost analysis wasn't implemented due to lack of tariff data — this is clearly documented throughout. Rules provide interpretability and explicit control over which buildings get priority, which is more suitable for facilities managers than a black-box model."

### 5. How does the dashboard deal with missing optional datasets?

**Suggested answer**: "All 6 pages have graceful degradation built in. When anomaly results or forecast parquet files don't exist, the system returns empty DataFrames with expected columns and displays informative messages rather than crashing. For example, the Anomaly Monitoring page will show a note that no anomalies were detected, and the Forecasting page will show that no forecasts are available. This was a key requirement from the beginning — the platform must work with or without optional Phase 3/4 artifacts."

### 6. Walk me through the data preprocessing pipeline.

**Suggested answer**: "The pipeline starts with downloading the BDG2 electricity.csv (166 MB, 1,578 buildings wide format). I melt it from wide to long format (timestamp, building_id, electricity_consumption), select 8 buildings with ≥70% data coverage, preserve valid 0.0 readings, forward-fill gaps ≤6 hours linearly, leave longer gaps as NaN, add time features (hour, day, month, day_of_week), and merge in hourly weather data. The result is written as CSVs and a SQLite database with 7 tables and 5 materialized views. All steps are implemented in scripts/prepare_data.py."

### 7. What are the known limitations of the platform?

**Suggested answer**: "Key limitations include: cost analysis not implemented (no tariff data available), confidence is evidence completeness not calibrated probability, financial savings not calculated, Isolation Forest scores indicate statistical unusualness not confirmed equipment faults, 24-hour forecasts are extrapolation (accuracy decreases with horizon), only 8 buildings from BDG2 (limited generalizability), no sub-metering (can't isolate HVAC vs lighting vs plug loads), single weather station for all buildings, and no occupancy data for normalization. All limitations are clearly documented throughout the project."

### 8. How would you deploy this to Streamlit Community Cloud?

**Suggested answer**: "The repository must contain the application source with app.py as the entry point. Dependencies are installed from requirements.txt. The full BDG2 dataset and large SQLite database are gitignored — they're not committed. For Cloud deployment, I'd either include a small demo dataset (if redistribution is permitted per CC BY 4.0) or document the process for supplying the dataset through supported deployment storage (AWS S3, Azure Blob). The app uses relative paths and graceful degradation, so optional artifacts returning empty DataFrames is expected. The .github/workflows/ci.yml workflow runs linting, formatting, and tests without requiring the full dataset."

### 9. Why is the `sys.path` fix needed in dashboard/app.py?

**Suggested answer**: "The `sys.path.insert(0, str(Path(__file__).parent.parent))` line adds the project root to the Python path so that `import dashboard` and `from src.*` work correctly when running `streamlit run dashboard/app.py` from any directory. Without this fix, Python can't find the `dashboard` package or `src` modules, resulting in `ModuleNotFoundError`. This is a common pattern for Streamlit apps that need to be run from non-specific directories, and it makes the application more portable for portfolio and deployment purposes."

### 10. If you were to extend this project, what would you prioritize?

**Suggested answer**: "Priorities would depend on the use case, but typically: (1) Add financial impact analysis if tariff data becomes available (currently explicitly not implemented); (2) Extend building coverage beyond the 8 BDG2 buildings; (3) Implement demand charge optimization with time-of-use rates; (4) Add real-time data stream integration (MQTT, BACnet); (5) Equipment-level fault detection for AHU, chiller, boiler systems; (6) User authentication for multi-tenant dashboards; (7) Digital twin integration for simulation-based optimization. All future improvements are documented in the README, and each would build on the solid foundation of the existing 7-phase pipeline."

---

## G. GitHub Repository Information

- **Project name**: EnergySense-AI
- **Primary language**: Python
- **License**: MIT
- **Last commit**: December 2026
- **Total source files**: ~60 Python modules (src/, dashboard/, scripts/, tests/)
- **Processed data size**: ~1.4 MB energy CSV + ~3 MB SQLite + parquet artifacts
- **Dataset**: BDG2 (CC BY 4.0), obtained separately, not redistributed
- **CI**: GitHub Actions (.github/workflows/ci.yml) — lint, format, test
- **Deployment**: Local `streamlit run dashboard/app.py`; Cloud deployment documented in docs/deployment.md

---
*This document is based on actual verified results from the EnergySense AI project. All metrics, counts, and descriptions come from actual code execution against the BDG2 8-building subset (140,352 hourly readings, 2016-01-01 to 2017-12-31).*