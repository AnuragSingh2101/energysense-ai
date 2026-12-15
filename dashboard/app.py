"""
EnergySense Dashboard - Main Streamlit Application

Interactive dashboard for building energy analytics and optimization.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import yaml
from datetime import datetime, timedelta
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.database import DatabaseManager
from src.analytics import EnergyAnalytics
from src.reporting import ReportGenerator

# Page configuration
st.set_page_config(
    page_title="EnergySense - Smart Building Energy Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load configuration
@st.cache_data
def load_config():
    with open("config/settings.yaml", 'r') as f:
        return yaml.safe_load(f)

config = load_config()
dashboard_config = config['dashboard']

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748b;
        margin-bottom: 2rem;
    }
    .kpi-card {
        background: linear-gradient(135deg, #f8fafc 0%, #f1f5f9 100%);
        border-radius: 12px;
        padding: 1.5rem;
        border-left: 4px solid #3b82f6;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    .kpi-value {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1e3a8a;
    }
    .kpi-label {
        font-size: 0.875rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-delta {
        font-size: 0.875rem;
        font-weight: 600;
    }
    .positive { color: #10b981; }
    .negative { color: #ef4444; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background-color: #f8fafc;
        border-radius: 8px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3b82f6;
        color: white;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1e3a8a;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize database and analytics
@st.cache_resource
def get_database():
    return DatabaseManager()

@st.cache_resource
def get_analytics():
    return EnergyAnalytics()

db = get_database()
analytics = get_analytics()

# Sidebar
with st.sidebar:
    st.markdown("### ⚡ EnergySense")
    st.markdown("**Smart Building Energy Intelligence**")
    st.divider()
    
    # Date range filter
    st.markdown("#### 📅 Date Range")
    
    # Get available date range
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT MIN(timestamp), MAX(timestamp) FROM energy_readings")
        min_ts, max_ts = cursor.fetchone()
    
    if min_ts and max_ts:
        min_date = pd.to_datetime(min_ts).date()
        max_date = pd.to_datetime(max_ts).date()
        
        default_start = max_date - timedelta(days=dashboard_config['default_date_range_days'])
        default_start = max(default_start, min_date)
        
        date_range = st.date_input(
            "Select date range",
            value=(default_start, max_date),
            min_value=min_date,
            max_value=max_date
        )
        
        if len(date_range) == 2:
            start_date = date_range[0].strftime('%Y-%m-%d')
            end_date = date_range[1].strftime('%Y-%m-%d')
        else:
            start_date = min_date.strftime('%Y-%m-%d')
            end_date = max_date.strftime('%Y-%m-%d')
    else:
        start_date = None
        end_date = None
        st.warning("No data available")
    
    st.divider()
    
    # Building filter
    st.markdown("#### 🏢 Building Selection")
    
    @st.cache_data
    def get_buildings():
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT building_id FROM buildings ORDER BY building_id")
            return [row[0] for row in cursor.fetchall()]
    
    buildings = get_buildings()
    selected_buildings = st.multiselect(
        "Select buildings",
        options=buildings,
        default=buildings[:5] if len(buildings) > 5 else buildings
    )
    
    # Building type filter
    @st.cache_data
    def get_building_types():
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT DISTINCT building_type FROM buildings WHERE building_type IS NOT NULL")
            return [row[0] for row in cursor.fetchall()]
    
    building_types = get_building_types()
    selected_types = st.multiselect(
        "Building types",
        options=building_types,
        default=building_types
    )
    
    st.divider()
    
    # Anomaly filter
    st.markdown("#### ⚠️ Anomaly Filter")
    show_anomalies = st.checkbox("Show only anomalous readings", value=False)
    
    st.divider()
    
    # Data refresh
    if st.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    
    st.caption(f"Data range: {min_ts} to {max_ts}")

# Main content
st.markdown('<div class="main-header">⚡ EnergySense</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Smart Building Energy Intelligence Platform</div>', unsafe_allow_html=True)

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Executive Overview",
    "🏢 Building Analytics",
    "⚠️ Anomaly Monitoring",
    "🔮 Energy Forecasting",
    "💡 Energy Insights",
    "📋 Data Quality & Reports"
])

# ============================================================
# TAB 1: EXECUTIVE OVERVIEW
# ============================================================
with tab1:
    st.markdown('<div class="section-header">Executive Overview</div>', unsafe_allow_html=True)
    
    # Get KPIs
    @st.cache_data(ttl=300)
    def get_kpis(start_date, end_date):
        return analytics.get_executive_kpis(start_date, end_date)
    
    kpis = get_kpis(start_date, end_date)
    
    # KPI Cards
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{kpis.get('total_consumption', 0):,.0f}</div>
            <div class="kpi-label">Total Consumption (kWh)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{kpis.get('avg_consumption', 0):,.1f}</div>
            <div class="kpi-label">Avg Hourly (kWh)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{kpis.get('peak_consumption', 0):,.1f}</div>
            <div class="kpi-label">Peak Consumption (kWh)</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{kpis.get('building_count', 0)}</div>
            <div class="kpi-label">Buildings Analyzed</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col5:
        anomaly_count = kpis.get('anomaly_count', 0)
        delta_class = "negative" if anomaly_count > 0 else "positive"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{anomaly_count}</div>
            <div class="kpi-label">Anomalies Detected</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col6:
        trend = kpis.get('consumption_trend', 'unknown')
        trend_icon = {"increasing": "📈", "decreasing": "📉", "stable": "➡️"}.get(trend, "❓")
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{trend_icon}</div>
            <div class="kpi-label">Trend: {trend.title()}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Charts row 1
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📈 Consumption Trend")
        @st.cache_data(ttl=300)
        def get_daily_data(start_date, end_date):
            return analytics.db.get_daily_consumption(start_date=start_date, end_date=end_date)
        
        daily_data = get_daily_data(start_date, end_date)
        if not daily_data.empty:
            # Aggregate across buildings
            daily_agg = daily_data.groupby('date')['total_consumption'].sum().reset_index()
            daily_agg['date'] = pd.to_datetime(daily_agg['date'])
            
            fig = px.line(daily_agg, x='date', y='total_consumption',
                         title='Daily Total Energy Consumption',
                         labels={'total_consumption': 'Consumption (kWh)', 'date': 'Date'})
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data for selected period")
    
    with col2:
        st.markdown("#### 🏢 Top Consuming Buildings")
        @st.cache_data(ttl=300)
        def get_building_consumption(start_date, end_date):
            return analytics.db.get_building_consumption(start_date=start_date, end_date=end_date)
        
        building_consumption = get_building_consumption(start_date, end_date)
        if not building_consumption.empty:
            top10 = building_consumption.head(10)
            fig = px.bar(top10, x='building_id', y='total_consumption',
                        title='Top 10 Buildings by Total Consumption',
                        labels={'total_consumption': 'Total Consumption (kWh)', 'building_id': 'Building ID'},
                        color='total_consumption', color_continuous_scale='Blues')
            fig.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No building data available")
    
    # Charts row 2
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### ⏰ Hourly Consumption Profile")
        @st.cache_data(ttl=300)
        def get_hourly_profile(start_date, end_date):
            return analytics.db.get_hourly_profile(start_date=start_date, end_date=end_date)
        
        hourly_data = get_hourly_profile(start_date, end_date)
        if not hourly_data.empty:
            # Average across buildings
            hourly_avg = hourly_data.groupby('hour')['avg_consumption'].mean().reset_index()
            
            fig = px.line(hourly_avg, x='hour', y='avg_consumption',
                         title='Average Hourly Consumption Profile',
                         labels={'avg_consumption': 'Avg Consumption (kWh)', 'hour': 'Hour of Day'},
                         markers=True)
            fig.update_layout(height=400, xaxis=dict(tickmode='linear', dtick=2))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hourly data available")
    
    with col2:
        st.markdown("#### 📅 Weekday vs Weekend")
        @st.cache_data(ttl=300)
        def get_weekday_weekend(start_date, end_date):
            return analytics.db.get_weekday_weekend_comparison(start_date=start_date, end_date=end_date)
        
        wd_data = get_weekday_weekend(start_date, end_date)
        if not wd_data.empty:
            wd_data['day_type'] = wd_data['is_weekend'].map({0: 'Weekday', 1: 'Weekend'})
            
            fig = px.box(wd_data, x='day_type', y='avg_consumption',
                        title='Weekday vs Weekend Consumption Distribution',
                        labels={'avg_consumption': 'Avg Consumption (kWh)', 'day_type': 'Day Type'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No weekday/weekend data available")
    
    # Temperature correlation
    st.markdown("#### 🌡️ Temperature vs Consumption")
    corr = kpis.get('temp_consumption_correlation', 0)
    st.metric("Temperature-Consumption Correlation", f"{corr:.3f}", 
              help="Positive = cooling dominated, Negative = heating dominated")
    
    # Quick stats table
    if not building_consumption.empty:
        st.markdown("#### 📋 Building Summary")
        display_df = building_consumption[['building_id', 'total_consumption', 'avg_consumption', 
                                           'peak_consumption', 'reading_count']].copy()
        display_df.columns = ['Building', 'Total (kWh)', 'Avg (kWh)', 'Peak (kWh)', 'Readings']
        display_df['Total (kWh)'] = display_df['Total (kWh)'].round(0).astype(int)
        display_df['Avg (kWh)'] = display_df['Avg (kWh)'].round(1)
        display_df['Peak (kWh)'] = display_df['Peak (kWh)'].round(1)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

# ============================================================
# TAB 2: BUILDING ANALYTICS
# ============================================================
with tab2:
    st.markdown('<div class="section-header">Building Analytics</div>', unsafe_allow_html=True)
    
    if not selected_buildings:
        st.warning("Please select at least one building from the sidebar")
    else:
        # Building selector for detailed view
        detail_building = st.selectbox("Select building for detailed analysis", selected_buildings)
        
        # Building info
        with db.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM buildings WHERE building_id = ?", (detail_building,))
            building_info = cursor.fetchone()
        
        if building_info:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Building Type", building_info['building_type'] or 'N/A')
            with col2:
                st.metric("Primary Use", building_info['primary_use'] or 'N/A')
            with col3:
                st.metric("Floor Area", f"{building_info['gross_floor_area']:,.0f} sqft" if building_info['gross_floor_area'] else 'N/A')
            with col4:
                st.metric("Year Built", building_info['year_built'] or 'N/A')
        
        st.divider()
        
        # Patterns for selected building
        patterns = analytics.get_consumption_patterns(detail_building, start_date, end_date)
        
        # Hourly profile
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### ⏰ Hourly Profile")
            if not patterns['hourly'].empty:
                fig = px.line(patterns['hourly'], x='hour', y='avg_consumption',
                             title=f'Hourly Consumption - {detail_building}',
                             labels={'avg_consumption': 'Avg Consumption (kWh)', 'hour': 'Hour'},
                             markers=True)
                fig.update_layout(height=400, xaxis=dict(tickmode='linear', dtick=2))
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 📅 Daily Trend")
            if not patterns['daily'].empty:
                daily_df = patterns['daily'].copy()
                daily_df['date'] = pd.to_datetime(daily_df['date'])
                fig = px.line(daily_df, x='date', y='total_consumption',
                             title=f'Daily Consumption - {detail_building}',
                             labels={'total_consumption': 'Consumption (kWh)', 'date': 'Date'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        # Monthly and Weekday/Weekend
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📆 Monthly Consumption")
            if not patterns['monthly'].empty:
                fig = px.bar(patterns['monthly'], x='year_month', y='total_consumption',
                            title=f'Monthly Consumption - {detail_building}',
                            labels={'total_consumption': 'Consumption (kWh)', 'year_month': 'Month'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### 📊 Weekday vs Weekend")
            if not patterns['weekday_weekend'].empty:
                wd = patterns['weekday_weekend'].copy()
                wd['day_type'] = wd['is_weekend'].map({0: 'Weekday', 1: 'Weekend'})
                fig = px.bar(wd, x='day_type', y='avg_consumption',
                            title=f'Weekday vs Weekend - {detail_building}',
                            labels={'avg_consumption': 'Avg Consumption (kWh)', 'day_type': ''},
                            color='day_type')
                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        
        # Building comparison
        if len(selected_buildings) > 1:
            st.markdown("#### 🏢 Building Comparison")
            comparison = analytics.get_building_comparison(selected_buildings, start_date, end_date)
            if not comparison.empty:
                comparison['date'] = pd.to_datetime(comparison['date'])
                fig = px.line(comparison, x='date', y='daily_consumption', color='building_id',
                             title='Daily Consumption Comparison',
                             labels={'daily_consumption': 'Consumption (kWh)', 'date': 'Date', 'building_id': 'Building'})
                fig.update_layout(height=500)
                st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 3: ANOMALY MONITORING
# ============================================================
with tab3:
    st.markdown('<div class="section-header">Anomaly Monitoring</div>', unsafe_allow_html=True)
    
    @st.cache_data(ttl=300)
    def get_anomaly_data(building_id, start_date, end_date):
        return analytics.get_anomaly_analysis(building_id, start_date, end_date)
    
    building_filter = selected_buildings[0] if selected_buildings else None
    anomaly_data = get_anomaly_data(building_filter, start_date, end_date)
    
    summary = anomaly_data.get('summary', {})
    anomalies_df = anomaly_data.get('anomalies', pd.DataFrame())
    all_results_df = anomaly_data.get('all_results', pd.DataFrame())
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Anomalies", summary.get('total_anomalies', 0))
    with col2:
        st.metric("Anomaly Rate", f"{summary.get('anomaly_rate', 0):.2f}%")
    with col3:
        st.metric("Avg Anomaly Score", f"{summary.get('avg_anomaly_score', 0):.3f}")
    with col4:
        st.metric("Buildings Affected", summary.get('buildings_affected', 0))
    
    st.divider()
    
    if not anomalies_df.empty:
        # Anomalies over time
        st.markdown("#### 📈 Anomalies Over Time")
        anomalies_df['timestamp'] = pd.to_datetime(anomalies_df['timestamp'])
        
        # Time series with anomalies highlighted
        if not all_results_df.empty:
            all_results_df['timestamp'] = pd.to_datetime(all_results_df['timestamp'])
            
            fig = go.Figure()
            
            # Normal readings
            normal = all_results_df[all_results_df['is_anomaly'] == 0]
            if len(normal) > 0:
                # Sample for performance
                normal_sample = normal.sample(min(5000, len(normal)))
                fig.add_trace(go.Scattergl(
                    x=normal_sample['timestamp'],
                    y=normal_sample['electricity_consumption'],
                    mode='markers',
                    name='Normal',
                    marker=dict(color='#3b82f6', size=3, opacity=0.5)
                ))
            
            # Anomalies
            fig.add_trace(go.Scattergl(
                x=anomalies_df['timestamp'],
                y=anomalies_df['electricity_consumption'],
                mode='markers',
                name='Anomaly',
                marker=dict(color='#ef4444', size=8, symbol='x', opacity=0.8)
            ))
            
            fig.update_layout(
                title='Energy Consumption with Anomalies Highlighted',
                xaxis_title='Timestamp',
                yaxis_title='Consumption (kWh)',
                height=500,
                hovermode='closest'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Anomaly distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 📊 Anomalies by Building")
            if 'by_building' in summary:
                by_building_df = pd.DataFrame(summary['by_building'])
                fig = px.bar(by_building_df, x='building_id', y='anomaly_count',
                            title='Anomaly Count by Building',
                            labels={'anomaly_count': 'Anomaly Count', 'building_id': 'Building'},
                            color='avg_score', color_continuous_scale='Reds')
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("#### ⏰ Anomalies by Hour")
            if 'hour' in anomalies_df.columns:
                hour_counts = anomalies_df.groupby('hour').size().reset_index(name='count')
                fig = px.bar(hour_counts, x='hour', y='count',
                            title='Anomaly Distribution by Hour',
                            labels={'count': 'Anomaly Count', 'hour': 'Hour of Day'})
                fig.update_layout(height=400, xaxis=dict(tickmode='linear', dtick=2))
                st.plotly_chart(fig, use_container_width=True)
        
        # Anomaly table
        st.markdown("#### 📋 Anomaly Details")
        display_cols = ['building_id', 'timestamp', 'electricity_consumption', 'anomaly_score']
        if all(c in anomalies_df.columns for c in display_cols):
            display_df = anomalies_df[display_cols].copy()
            display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
            display_df['electricity_consumption'] = display_df['electricity_consumption'].round(2)
            display_df['anomaly_score'] = display_df['anomaly_score'].round(3)
            display_df.columns = ['Building', 'Timestamp', 'Consumption (kWh)', 'Anomaly Score']
            st.dataframe(display_df.sort_values('Anomaly Score').head(50), 
                        use_container_width=True, hide_index=True)
        
        # Download button
        csv = anomalies_df.to_csv(index=False)
        st.download_button(
            "📥 Download Anomaly Data (CSV)",
            csv,
            f"anomalies_{datetime.now().strftime('%Y%m%d')}.csv",
            "text/csv",
            use_container_width=True
        )
    else:
        st.info("No anomalies detected for the selected period/building")

# ============================================================
# TAB 4: ENERGY FORECASTING
# ============================================================
with tab4:
    st.markdown('<div class="section-header">Energy Forecasting</div>', unsafe_allow_html=True)
    
    forecast_building = st.selectbox("Select building for forecasting", 
                                     selected_buildings if selected_buildings else buildings)
    
    @st.cache_data(ttl=300)
    def get_forecast_data(building_id):
        return analytics.get_forecast_analysis(building_id=building_id)
    
    forecast_data = get_forecast_data(forecast_building)
    forecasts_df = forecast_data.get('forecasts', pd.DataFrame())
    metrics = forecast_data.get('metrics', {})
    
    # Model metrics
    if metrics:
        st.markdown("#### 📊 Model Performance (Test Set)")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("MAE", f"{metrics.get('mae', 0):.2f} kWh")
        with col2:
            st.metric("RMSE", f"{metrics.get('rmse', 0):.2f} kWh")
        with col3:
            mape = metrics.get('mape')
            st.metric("MAPE", f"{mape:.1f}%" if mape else "N/A")
    
    if not forecasts_df.empty:
        forecasts_df['timestamp'] = pd.to_datetime(forecasts_df['timestamp'])
        
        # Separate test and future predictions
        test_preds = forecasts_df[forecasts_df['is_future'] == 0]
        future_preds = forecasts_df[forecasts_df['is_future'] == 1]
        
        # Model selector
        available_models = forecasts_df['model_name'].unique().tolist()
        selected_model = st.selectbox("Select model", available_models)
        
        model_data = forecasts_df[forecasts_df['model_name'] == selected_model]
        model_test = model_data[model_data['is_future'] == 0]
        model_future = model_data[model_data['is_future'] == 1]
        
        # Actual vs Predicted (Test)
        if not model_test.empty:
            st.markdown("#### 📈 Actual vs Predicted (Test Set)")
            
            fig = go.Figure()
            
            # Actual
            if 'actual_consumption' in model_test.columns:
                fig.add_trace(go.Scatter(
                    x=model_test['timestamp'],
                    y=model_test['actual_consumption'],
                    mode='lines',
                    name='Actual',
                    line=dict(color='#3b82f6', width=2)
                ))
            
            # Predicted
            fig.add_trace(go.Scatter(
                x=model_test['timestamp'],
                y=model_test['predicted_consumption'],
                mode='lines',
                name='Predicted',
                line=dict(color='#ef4444', width=2, dash='dash')
            ))
            
            fig.update_layout(
                title=f'{selected_model} - Actual vs Predicted',
                xaxis_title='Timestamp',
                yaxis_title='Consumption (kWh)',
                height=400,
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Scatter plot
            if 'actual_consumption' in model_test.columns:
                st.markdown("#### 🎯 Prediction Accuracy")
                fig = px.scatter(model_test, x='actual_consumption', y='predicted_consumption',
                                title='Predicted vs Actual',
                                labels={'actual_consumption': 'Actual (kWh)', 'predicted_consumption': 'Predicted (kWh)'},
                                trendline='ols')
                # Add perfect prediction line
                min_val = min(model_test['actual_consumption'].min(), model_test['predicted_consumption'].min())
                max_val = max(model_test['actual_consumption'].max(), model_test['predicted_consumption'].max())
                fig.add_shape(type='line', x0=min_val, y0=min_val, x1=max_val, y1=max_val,
                             line=dict(dash='dot', color='gray'))
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        
        # Future Forecast
        if not model_future.empty:
            st.markdown("#### 🔮 Future Forecast (Next 24 Hours)")
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=model_future['timestamp'],
                y=model_future['predicted_consumption'],
                mode='lines+markers',
                name='Forecast',
                line=dict(color='#10b981', width=3),
                marker=dict(size=6)
            ))
            
            fig.update_layout(
                title=f'{selected_model} - 24 Hour Forecast for {forecast_building}',
                xaxis_title='Timestamp',
                yaxis_title='Predicted Consumption (kWh)',
                height=400,
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Forecast table
            display_df = model_future[['timestamp', 'predicted_consumption']].copy()
            display_df['timestamp'] = display_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
            display_df['predicted_consumption'] = display_df['predicted_consumption'].round(2)
            display_df.columns = ['Timestamp', 'Predicted Consumption (kWh)']
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # Download
            csv = model_future.to_csv(index=False)
            st.download_button(
                "📥 Download Forecast (CSV)",
                csv,
                f"forecast_{forecast_building}_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv",
                use_container_width=True
            )
    else:
        st.info("No forecast data available. Run the forecasting pipeline first.")

# ============================================================
# TAB 5: ENERGY INSIGHTS
# ============================================================
with tab5:
    st.markdown('<div class="section-header">Energy Insights & Recommendations</div>', unsafe_allow_html=True)
    
    @st.cache_data(ttl=300)
    def get_recommendations(building_id):
        return analytics.get_recommendations(building_id)
    
    rec_building = st.selectbox("Filter by building", 
                                ['All'] + (selected_buildings if selected_buildings else buildings))
    
    filter_building = None if rec_building == 'All' else rec_building
    recommendations = get_recommendations(filter_building)
    
    if not recommendations.empty:
        # Priority filter
        priority_filter = st.multiselect(
            "Filter by priority",
            options=['High', 'Medium', 'Low'],
            default=['High', 'Medium', 'Low']
        )
        
        filtered_recs = recommendations[recommendations['priority'].isin(priority_filter)]
        
        # Summary
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("High Priority", len(recommendations[recommendations['priority'] == 'High']))
        with col2:
            st.metric("Medium Priority", len(recommendations[recommendations['priority'] == 'Medium']))
        with col3:
            st.metric("Low Priority", len(recommendations[recommendations['priority'] == 'Low']))
        
        st.divider()
        
        # Display recommendations
        for _, rec in filtered_recs.iterrows():
            priority_colors = {'High': '#ef4444', 'Medium': '#f39c12', 'Low': '#10b981'}
            color = priority_colors.get(rec['priority'], '#64748b')
            
            with st.expander(f"🏢 {rec['building_id']} | {rec['priority']} | {rec['pattern_detected']}"):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Description:** {rec['description']}")
                    st.markdown(f"**Supporting Metric:** {rec['supporting_metric']}")
                    st.markdown(f"**Suggested Investigation:** {rec['suggested_investigation']}")
                
                with col2:
                    st.markdown(f"**Type:** {rec['recommendation_type']}")
                    st.markdown(f"**Priority:** :{rec['priority'].lower()}[{rec['priority']}]")
                    st.markdown(f"**Confidence:** {rec['confidence']:.0%}")
        
        # Download
        csv = filtered_recs.to_csv(index=False)
        st.download_button(
            "📥 Download Recommendations (CSV)",
            csv,
            f"recommendations_{datetime.now().strftime('%Y%m%d')}.csv",
            "text/csv",
            use_container_width=True
        )
    else:
        st.info("No recommendations available. Run the recommendation engine first.")

# ============================================================
# TAB 6: DATA QUALITY & REPORTS
# ============================================================
with tab6:
    st.markdown('<div class="section-header">Data Quality & Reports</div>', unsafe_allow_html=True)
    
    @st.cache_data(ttl=300)
    def get_quality_stats():
        return db.get_data_quality_stats()
    
    quality_stats = get_quality_stats()
    
    # Overview metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Readings", f"{quality_stats.get('total_readings', 0):,}")
    with col2:
        st.metric("Buildings", quality_stats.get('building_count', 0))
    with col3:
        st.metric("Missing Consumption", quality_stats.get('missing_consumption', 0))
    with col4:
        st.metric("Negative Consumption", quality_stats.get('negative_consumption', 0))
    
    st.divider()
    
    # Date range
    date_range = quality_stats.get('date_range', {})
    st.markdown(f"**Data Period:** {date_range.get('start', 'N/A')} to {date_range.get('end', 'N/A')}")
    
    # Readings per building
    st.markdown("#### 📊 Readings per Building")
    building_counts = quality_stats.get('readings_per_building', {})
    if building_counts:
        counts_df = pd.DataFrame(list(building_counts.items()), columns=['Building', 'Readings'])
        fig = px.bar(counts_df, x='Building', y='Readings',
                    title='Data Coverage by Building')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Data gaps
    st.markdown("#### ⚠️ Data Gaps")
    gaps = quality_stats.get('data_gaps', {})
    if gaps:
        gaps_df = pd.DataFrame(list(gaps.items()), columns=['Building', 'Gap Count'])
        st.dataframe(gaps_df, use_container_width=True, hide_index=True)
    else:
        st.success("No significant data gaps detected")
    
    # Building coverage details
    st.markdown("#### 📋 Building Coverage Details")
    coverage = quality_stats.get('building_coverage', {})
    if coverage:
        cov_df = pd.DataFrame([
            {'Building': k, 'Start': v['start'], 'End': v['end'], 'Readings': v['count']}
            for k, v in coverage.items()
        ])
        st.dataframe(cov_df, use_container_width=True, hide_index=True)
    
    st.divider()
    
    # Report generation
    st.markdown("#### 📄 Generate Reports")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("📊 Generate Executive Summary (HTML)", use_container_width=True):
            with st.spinner("Generating report..."):
                generator = ReportGenerator()
                report = generator.generate_executive_summary(start_date, end_date)
                path = generator.save_html_report(report, 'executive_summary.html')
                generator.close()
                st.success(f"Report saved to {path}")
    
    with col2:
        if st.button("📋 Generate Data Quality Report (HTML)", use_container_width=True):
            with st.spinner("Generating report..."):
                generator = ReportGenerator()
                report = generator.generate_data_quality_report()
                path = generator.save_html_report(report, 'data_quality.html')
                generator.close()
                st.success(f"Report saved to {path}")
    
    # CSV exports
    st.markdown("#### 📥 CSV Exports")
    
    export_col1, export_col2, export_col3 = st.columns(3)
    
    with export_col1:
        if st.button("Export Consumption Data", use_container_width=True):
            query = f"""
                SELECT * FROM energy_readings 
                WHERE timestamp BETWEEN '{start_date}' AND '{end_date}'
            """
            df = db.execute_query(query)
            csv = df.to_csv(index=False)
            st.download_button(
                "Download",
                csv,
                f"consumption_{start_date}_to_{end_date}.csv",
                "text/csv"
            )
    
    with export_col2:
        if st.button("Export Anomaly Data", use_container_width=True):
            query = f"""
                SELECT * FROM anomaly_results 
                WHERE timestamp BETWEEN '{start_date}' AND '{end_date}'
            """
            df = db.execute_query(query)
            csv = df.to_csv(index=False)
            st.download_button(
                "Download",
                csv,
                f"anomalies_{start_date}_to_{end_date}.csv",
                "text/csv"
            )
    
    with export_col3:
        if st.button("Export Forecasts", use_container_width=True):
            query = "SELECT * FROM forecasts"
            df = db.execute_query(query)
            csv = df.to_csv(index=False)
            st.download_button(
                "Download",
                csv,
                f"forecasts_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv"
            )

# Footer
st.divider()
st.caption("""
EnergySense - Smart Building Energy Intelligence Platform | 
Data Source: Building Data Genome Project 2 (BDG2) | 
Built with Streamlit, Plotly, Scikit-learn, SQLite
""")

# Close connections on exit
# Note: In Streamlit, connections are managed per session