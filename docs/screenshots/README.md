# EnergySense AI — Dashboard Screenshots Checklist

This document lists the required UI screenshots for the EnergySense AI project portfolio. All screenshots must be captured from the real running application — do not fabricate or generate fake screenshots.

## How to Capture Screenshots

1. **Activate the virtual environment**:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```

2. **Launch the dashboard**:
   ```powershell
   streamlit run dashboard\app.py
   ```

3. **Open the browser** at `http://localhost:8502` or `http://localhost:8503`

4. **Navigate through all 6 pages** and capture screenshots

5. **Save PNG files** to: `docs/screenshots/`

## Screenshot Checklist

| # | Page | Key Elements to Capture | File Name |
|---|------|------------------------|-----------|
| 1 | **Executive Overview** | KPI cards (total consumption, unique buildings, avg. consumption, anomaly count), daily trend chart (line), top 5 buildings bar chart, hourly profile chart, weekday vs weekend comparison (bar or pie) | `01_executive_overview.png` |
| 2 | **Building Analytics** | Building selector (multi-select dropdown), building metadata display (type, use, sqm), hourly consumption profile (line chart), daily consumption trend (line), monthly trend (line), multi-building comparison with area normalization (grouped bar or line) | `02_building_analytics.png` |
| 3 | **Anomaly Monitoring** | Anomaly time series (line chart with normal line + highlighted anomalies), anomaly distribution by building (bar chart), anomaly distribution by hour of day (bar or polar chart), anomaly details table (building_id, timestamp, score, severity), CSV download button visible | `03_anomaly_monitoring.png` |
| 4 | **Energy Forecasting** | Actual vs predicted (test set) scatter or time series chart, 24-hour future forecast chart (line with actual/historical + predicted future), model comparison bar chart (MAE/RMSE/MAPE), residual analysis placeholder or error distribution | `04_energy_forecasting.png` |
| 5 | **Optimization Recommendations** | Priority breakdown (bar chart: critical/high/medium/low counts), recommendation cards with title, priority, supporting metric, suggested investigation, status filter (New/In Progress/Resolved/Dismissed), CSV download button visible | `05_optimization_recommendations.png` |
| 6 | **Data Quality & Reports** | Coverage metrics (readings per building bar chart), dataset availability checks (✅/❌ icons per phase), readings per building bar chart, CSV/HTML export buttons visible, data quality log summary | `06_data_quality_reports.png` |

## File Naming Convention

Use the exact format: `01_executive_overview.png`, `02_building_analytics.png`, etc.

- Numbers: 01-06 (two digits with leading zero)
- Separator: underscore `_`
- File extension: `.png`
- Directory: `docs/screenshots/`

## Important Notes

- ✅ **Only capture from the real running application** — do not fabricate screenshots
- ✅ **All 6 pages must be captured** for the portfolio checklist
- ✅ **Screenshots should show valid data** from the BDG2 8-building subset
- ✅ **Include UI elements** (sidebar, filters, buttons, charts, tables) where visible
- ✅ **Do not crop out essential context** — include enough to verify the page is from EnergySense AI
- ⚠️ **If a page fails to load** (e.g., due to missing artifacts), capture what displays and note it in the portfolio documentation
- ⚠️ **Graceful degradation is a feature** — if Phase 3/4 artifacts are missing, the dashboard still functions; capture that state if it occurs

## Example Screenshot Descriptions (for portfolio documentation)

When documenting in your GitHub README or portfolio, use descriptions like:

> "![Executive Overview](docs/screenshots/01_executive_overview.png) — KPI cards showing total consumption (≈8,200 MWh), 8 unique buildings, average hourly consumption (~57.76 kWh), and 13 optimization recommendations. Daily trend chart shows consumption pattern across the 2016-2017 period. Top 5 buildings highlighted by total consumption."

> "![Anomaly Monitoring](docs/screenshots/03_anomaly_monitoring.png) — Anomaly time series for Building BLDG_003 showing normal hourly consumption with 4 flagged anomalies (marked in red). Anomaly distribution table shows building_id, count, and severity breakdown. CSV download available for export."

---

*Generated for Phase 7: Final Testing, Deployment & GitHub Portfolio Preparation*