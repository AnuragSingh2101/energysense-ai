"""
Recommendations Module for EnergySense

Generates rule-based energy efficiency recommendations from analysis results.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import yaml

logger = logging.getLogger(__name__)


class RecommendationEngine:
    """Generates energy efficiency recommendations based on data analysis."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize recommendation engine with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.rec_config = self.config['recommendations']
        self.preprocessing_config = self.config['preprocessing']
        
        self.building_id_col = self.preprocessing_config['building_id_column']
        self.timestamp_col = self.preprocessing_config['timestamp_column']
        self.consumption_col = self.preprocessing_config['consumption_column']
        
        self.overnight_hours = self.rec_config['overnight_hours']
        self.weekend_days = self.rec_config['weekend_days']
        self.high_threshold = self.rec_config['high_consumption_threshold']
        self.min_trend_duration = self.rec_config['min_trend_duration']
        self.priority_levels = self.rec_config['priority_levels']

    def analyze_overnight_consumption(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect unusually high overnight consumption."""
        recommendations = []
        
        for building_id in df[self.building_id_col].unique():
            building_df = df[df[self.building_id_col] == building_id].copy()
            
            # Filter overnight hours
            overnight = building_df[building_df['hour'].isin(self.overnight_hours)]
            daytime = building_df[~building_df['hour'].isin(self.overnight_hours)]
            
            if len(overnight) == 0 or len(daytime) == 0:
                continue
            
            overnight_avg = overnight[self.consumption_col].mean()
            daytime_avg = daytime[self.consumption_col].mean()
            overnight_std = overnight[self.consumption_col].std()
            
            # Check if overnight consumption is unusually high relative to daytime
            if daytime_avg > 0:
                ratio = overnight_avg / daytime_avg
                
                # Also check against building's own historical baseline
                overall_avg = building_df[self.consumption_col].mean()
                overall_std = building_df[self.consumption_col].std()
                
                # Flag if overnight is significantly higher than expected
                if ratio > 0.5 and overnight_avg > overall_avg + self.high_threshold * overall_std:
                    recommendations.append({
                        'building_id': building_id,
                        'recommendation_type': 'high_overnight_consumption',
                        'pattern_detected': 'Unusually high overnight electricity consumption',
                        'supporting_metric': f'Overnight avg: {overnight_avg:.2f} kWh, Daytime avg: {daytime_avg:.2f} kWh, Ratio: {ratio:.2f}',
                        'description': (f'Building {building_id} shows consistently higher electricity consumption '
                                       f'during overnight hours ({min(self.overnight_hours)}:00-{max(self.overnight_hours)+1}:00) '
                                       f'compared to daytime. Overnight average is {ratio:.1%} of daytime average.'),
                        'priority': self.priority_levels['high'] if ratio > 0.8 else self.priority_levels['medium'],
                        'suggested_investigation': ('Review HVAC night setback schedules, check for equipment running '
                                                   'unnecessarily overnight, verify lighting controls, '
                                                   'investigate possible data center or server room loads'),
                        'confidence': min(0.9, ratio)
                    })
        
        return recommendations

    def analyze_weekend_consumption(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect unusually high weekend consumption."""
        recommendations = []
        
        for building_id in df[self.building_id_col].unique():
            building_df = df[df[self.building_id_col] == building_id].copy()
            
            weekend = building_df[building_df['day_of_week'].isin(self.weekend_days)]
            weekday = building_df[~building_df['day_of_week'].isin(self.weekend_days)]
            
            if len(weekend) == 0 or len(weekday) == 0:
                continue
            
            weekend_avg = weekend[self.consumption_col].mean()
            weekday_avg = weekday[self.consumption_col].mean()
            
            if weekday_avg > 0:
                ratio = weekend_avg / weekday_avg
                
                # Flag if weekend consumption is close to or exceeds weekday
                if ratio > 0.7:
                    priority = self.priority_levels['high'] if ratio > 0.9 else self.priority_levels['medium']
                    
                    recommendations.append({
                        'building_id': building_id,
                        'recommendation_type': 'high_weekend_consumption',
                        'pattern_detected': 'Unusually high weekend electricity consumption',
                        'supporting_metric': f'Weekend avg: {weekend_avg:.2f} kWh, Weekday avg: {weekday_avg:.2f} kWh, Ratio: {ratio:.2f}',
                        'description': (f'Building {building_id} has weekend electricity consumption at {ratio:.1%} '
                                       f'of weekday levels. For non-operational buildings, this suggests '
                                       f'equipment running unnecessarily on weekends.'),
                        'priority': priority,
                        'suggested_investigation': ('Check weekend HVAC schedules, verify occupancy sensors, '
                                                   'review security/lighting systems, '
                                                   'confirm building automation system holiday schedules'),
                        'confidence': min(0.85, ratio)
                    })
        
        return recommendations

    def analyze_peak_patterns(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect repeated peak consumption during specific hours."""
        recommendations = []
        
        for building_id in df[self.building_id_col].unique():
            building_df = df[df[self.building_id_col] == building_id].copy()
            
            # Hourly average consumption
            hourly_avg = building_df.groupby('hour')[self.consumption_col].mean()
            hourly_std = building_df.groupby('hour')[self.consumption_col].std()
            overall_avg = building_df[self.consumption_col].mean()
            overall_std = building_df[self.consumption_col].std()
            
            # Find hours with consistently high consumption
            peak_hours = hourly_avg[hourly_avg > overall_avg + self.high_threshold * overall_std]
            
            if len(peak_hours) > 0:
                peak_list = peak_hours.index.tolist()
                peak_values = peak_hours.values
                
                recommendations.append({
                    'building_id': building_id,
                    'recommendation_type': 'repeated_peak_hours',
                    'pattern_detected': 'Repeated peak consumption during specific hours',
                    'supporting_metric': f'Peak hours: {peak_list}, Values: {peak_values.round(2).tolist()}, Overall avg: {overall_avg:.2f}',
                    'description': (f'Building {building_id} shows consistently high electricity consumption '
                                   f'during hours {peak_list}. These peaks are '
                                   f'{(peak_values / overall_avg - 1) * 100:.0f}% above the building average.'),
                    'priority': self.priority_levels['medium'],
                    'suggested_investigation': ('Identify equipment starting at these hours, check for '
                                               'simultaneous equipment startup, review demand management '
                                               'opportunities, consider load shifting'),
                    'confidence': 0.75
                })
        
        return recommendations

    def analyze_consumption_trends(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect sustained upward consumption trends."""
        recommendations = []
        
        for building_id in df[self.building_id_col].unique():
            building_df = df[df[self.building_id_col] == building_id].copy()
            building_df = building_df.sort_values(self.timestamp_col)
            
            # Daily aggregation
            daily = building_df.groupby(building_df[self.timestamp_col].dt.date)[self.consumption_col].mean()
            
            if len(daily) < self.min_trend_duration * 2:
                continue
            
            # Rolling linear regression to detect trends
            window = self.min_trend_duration
            trends = []
            
            for i in range(window, len(daily)):
                window_data = daily.iloc[i-window:i]
                x = np.arange(len(window_data))
                y = window_data.values
                
                if len(x) > 1 and y.std() > 0:
                    slope = np.polyfit(x, y, 1)[0]
                    trends.append(slope)
            
            if trends:
                avg_trend = np.mean(trends)
                recent_trend = np.mean(trends[-window:]) if len(trends) >= window else avg_trend
                
                # Positive trend (increasing consumption)
                if recent_trend > 0.1:  # More than 0.1 kWh/day increase
                    pct_change = (recent_trend * 30) / daily.mean() * 100  # Monthly % change
                    
                    recommendations.append({
                        'building_id': building_id,
                        'recommendation_type': 'upward_consumption_trend',
                        'pattern_detected': 'Sustained upward trend in electricity consumption',
                        'supporting_metric': f'Daily trend: {recent_trend:.3f} kWh/day, Monthly change: {pct_change:.1f}%',
                        'description': (f'Building {building_id} shows a sustained increase in electricity consumption '
                                       f'of approximately {pct_change:.1f}% per month over the last {window} days.'),
                        'priority': self.priority_levels['high'] if pct_change > 10 else self.priority_levels['medium'],
                        'suggested_investigation': ('Check for equipment degradation, verify control system calibration, '
                                                   'review recent operational changes, inspect for new loads, '
                                                   'consider energy audit'),
                        'confidence': min(0.8, abs(pct_change) / 20)
                    })
                
                # Negative trend (decreasing - could be good or indicate issues)
                elif recent_trend < -0.1:
                    pct_change = (recent_trend * 30) / daily.mean() * 100
                    
                    recommendations.append({
                        'building_id': building_id,
                        'recommendation_type': 'downward_consumption_trend',
                        'pattern_detected': 'Sustained downward trend in electricity consumption',
                        'supporting_metric': f'Daily trend: {recent_trend:.3f} kWh/day, Monthly change: {pct_change:.1f}%',
                        'description': (f'Building {building_id} shows a sustained decrease in electricity consumption '
                                       f'of approximately {abs(pct_change):.1f}% per month. '
                                       f'Verify this is due to efficiency measures and not equipment failure.'),
                        'priority': self.priority_levels['low'],
                        'suggested_investigation': ('Confirm energy efficiency measures are working, '
                                                   'verify no critical equipment is offline, '
                                                   'document successful strategies for replication'),
                        'confidence': min(0.7, abs(pct_change) / 20)
                    })
        
        return recommendations

    def analyze_anomaly_patterns(self, df: pd.DataFrame, 
                                 anomaly_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Generate recommendations based on anomaly detection results."""
        recommendations = []
        
        if anomaly_df.empty or 'is_anomaly' not in anomaly_df.columns:
            return recommendations
        
        anomalies = anomaly_df[anomaly_df['is_anomaly'] == 1]
        
        if len(anomalies) == 0:
            return recommendations
        
        for building_id in anomalies[self.building_id_col].unique():
            building_anomalies = anomalies[anomalies[self.building_id_col] == building_id]
            
            # Anomaly frequency
            anomaly_rate = len(building_anomalies) / len(anomaly_df[anomaly_df[self.building_id_col] == building_id]) * 100
            
            # Anomalies by hour
            if 'hour' in building_anomalies.columns:
                hourly_anomalies = building_anomalies.groupby('hour').size()
                peak_anomaly_hour = hourly_anomalies.idxmax() if len(hourly_anomalies) > 0 else None
            else:
                peak_anomaly_hour = None
            
            if anomaly_rate > 2:  # More than 2% anomaly rate
                recommendations.append({
                    'building_id': building_id,
                    'recommendation_type': 'high_anomaly_rate',
                    'pattern_detected': 'High frequency of unusual consumption patterns',
                    'supporting_metric': f'Anomaly rate: {anomaly_rate:.1f}%, Count: {len(building_anomalies)}',
                    'description': (f'Building {building_id} has an unusually high rate of anomalous consumption '
                                   f'patterns ({anomaly_rate:.1f}% of readings). '
                                   f'This may indicate equipment issues, control problems, or operational irregularities.'),
                    'priority': self.priority_levels['high'] if anomaly_rate > 5 else self.priority_levels['medium'],
                    'suggested_investigation': ('Review anomaly timestamps for patterns, check equipment logs '
                                               f'{"around hour " + str(peak_anomaly_hour) if peak_anomaly_hour is not None else ""}, '
                                               'verify sensor calibration, consider detailed energy audit'),
                    'confidence': min(0.85, anomaly_rate / 10)
                })
        
        return recommendations

    def analyze_temperature_sensitivity(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Analyze temperature-consumption relationship for HVAC optimization."""
        recommendations = []
        
        if 'temperature' not in df.columns:
            return recommendations
        
        for building_id in df[self.building_id_col].unique():
            building_df = df[df[self.building_id_col] == building_id].copy()
            
            # Remove rows without temperature
            building_df = building_df.dropna(subset=['temperature', self.consumption_col])
            
            if len(building_df) < 100:
                continue
            
            # Correlation
            corr = building_df['temperature'].corr(building_df[self.consumption_col])
            
            # Strong negative correlation suggests heating-dominated
            # Strong positive correlation suggests cooling-dominated
            if abs(corr) > 0.5:
                if corr < -0.5:
                    # Heating dominated - consumption increases as temp decreases
                    recommendations.append({
                        'building_id': building_id,
                        'recommendation_type': 'heating_dominated',
                        'pattern_detected': 'Strong heating-driven electricity consumption',
                        'supporting_metric': f'Temperature-consumption correlation: {corr:.2f}',
                        'description': (f'Building {building_id} shows strong negative correlation ({corr:.2f}) '
                                       f'between temperature and electricity consumption, '
                                       f'indicating heating-dominated load. Consumption increases significantly in cold weather.'),
                        'priority': self.priority_levels['medium'],
                        'suggested_investigation': ('Review heating system efficiency, check insulation, '
                                                   'verify heat pump vs resistance heating, '
                                                   'consider heat recovery, optimize heating setpoints'),
                        'confidence': min(0.8, abs(corr))
                    })
                elif corr > 0.5:
                    # Cooling dominated
                    recommendations.append({
                        'building_id': building_id,
                        'recommendation_type': 'cooling_dominated',
                        'pattern_detected': 'Strong cooling-driven electricity consumption',
                        'supporting_metric': f'Temperature-consumption correlation: {corr:.2f}',
                        'description': (f'Building {building_id} shows strong positive correlation ({corr:.2f}) '
                                       f'between temperature and electricity consumption, '
                                       f'indicating cooling-dominated load. Consumption increases significantly in hot weather.'),
                        'priority': self.priority_levels['medium'],
                        'suggested_investigation': ('Review cooling system efficiency (chillers, DX units), '
                                                   'check economizer operation, verify setpoints, '
                                                   'consider thermal storage, optimize cooling schedules'),
                        'confidence': min(0.8, abs(corr))
                    })
        
        return recommendations

    def generate_all_recommendations(self, df: pd.DataFrame, 
                                     anomaly_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Generate all recommendations from data analysis."""
        logger.info("Generating energy efficiency recommendations...")
        
        all_recommendations = []
        
        # Run all analyses
        all_recommendations.extend(self.analyze_overnight_consumption(df))
        all_recommendations.extend(self.analyze_weekend_consumption(df))
        all_recommendations.extend(self.analyze_peak_patterns(df))
        all_recommendations.extend(self.analyze_consumption_trends(df))
        all_recommendations.extend(self.analyze_temperature_sensitivity(df))
        
        if anomaly_df is not None:
            all_recommendations.extend(self.analyze_anomaly_patterns(df, anomaly_df))
        
        # Convert to DataFrame
        if all_recommendations:
            rec_df = pd.DataFrame(all_recommendations)
            
            # Add timestamp
            rec_df['created_at'] = pd.Timestamp.now()
            
            # Sort by priority
            priority_order = {'High': 1, 'Medium': 2, 'Low': 3}
            rec_df['priority_order'] = rec_df['priority'].map(priority_order)
            rec_df = rec_df.sort_values(['priority_order', 'building_id']).drop('priority_order', axis=1)
            
            logger.info(f"Generated {len(rec_df)} recommendations")
        else:
            rec_df = pd.DataFrame(columns=[
                'building_id', 'recommendation_type', 'pattern_detected',
                'supporting_metric', 'description', 'priority',
                'suggested_investigation', 'confidence', 'created_at'
            ])
            logger.info("No recommendations generated")
        
        return rec_df

    def save_recommendations(self, rec_df: pd.DataFrame) -> None:
        """Save recommendations to files."""
        # Save to parquet
        output_path = Path("data/processed/recommendations.parquet")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        rec_df.to_parquet(output_path, index=False)
        logger.info(f"Recommendations saved to {output_path}")
        
        # Save human-readable report
        report_path = Path("reports/recommendations_report.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_path, 'w') as f:
            f.write("# Energy Efficiency Recommendations Report\n\n")
            f.write(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            for _, rec in rec_df.iterrows():
                f.write(f"## {rec['building_id']}: {rec['pattern_detected']}\n\n")
                f.write(f"**Priority:** {rec['priority']}  \n")
                f.write(f"**Type:** {rec['recommendation_type']}  \n")
                f.write(f"**Confidence:** {rec['confidence']:.0%}  \n")
                f.write(f"**Supporting Metric:** {rec['supporting_metric']}  \n\n")
                f.write(f"{rec['description']}\n\n")
                f.write(f"**Suggested Investigation:** {rec['suggested_investigation']}\n\n")
                f.write("---\n\n")
        
        logger.info(f"Recommendations report saved to {report_path}")


def run_recommendations(config_path: str = "config/settings.yaml") -> pd.DataFrame:
    """Run complete recommendation generation pipeline."""
    logging.basicConfig(level=logging.INFO)
    
    # Load processed data
    data_path = Path("data/processed/analytical_dataset.parquet")
    if not data_path.exists():
        raise FileNotFoundError(f"Processed data not found at {data_path}. Run preprocessing first.")
    
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded data: {df.shape}")
    
    # Load anomaly results if available
    anomaly_path = Path("data/processed/anomaly_results.parquet")
    anomaly_df = None
    if anomaly_path.exists():
        anomaly_df = pd.read_parquet(anomaly_path)
        logger.info(f"Loaded anomaly results: {anomaly_df.shape}")
    
    # Generate recommendations
    engine = RecommendationEngine(config_path)
    recommendations = engine.generate_all_recommendations(df, anomaly_df)
    
    # Save
    engine.save_recommendations(recommendations)
    
    return recommendations


def main():
    """Main function for command-line usage."""
    recs = run_recommendations()
    print(f"Generated {len(recs)} recommendations")
    if len(recs) > 0:
        print(recs[['building_id', 'recommendation_type', 'priority', 'pattern_detected']].to_string())


if __name__ == "__main__":
    main()