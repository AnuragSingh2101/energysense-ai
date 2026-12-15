"""
Reporting Module for EnergySense

Generates automated reports in CSV and HTML formats.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import yaml
import json
from datetime import datetime
from src.database import DatabaseManager
from src.analytics import EnergyAnalytics

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generates automated reports from analysis results."""

    def __init__(self, config_path: str = "config/settings.yaml"):
        """Initialize report generator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.report_config = self.config['reporting']
        self.output_dir = Path(self.report_config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.db = DatabaseManager(config_path)
        self.analytics = EnergyAnalytics(config_path)

    def generate_executive_summary(self, start_date: Optional[str] = None,
                                   end_date: Optional[str] = None) -> Dict[str, Any]:
        """Generate executive summary data."""
        kpis = self.analytics.get_executive_kpis(start_date, end_date)
        
        # Building rankings
        rankings = self.analytics.get_building_rankings(start_date, end_date, limit=10)
        
        # Anomaly summary
        anomaly_analysis = self.analytics.get_anomaly_analysis(start_date=start_date, end_date=end_date)
        
        # Forecast metrics
        forecast_analysis = self.analytics.get_forecast_analysis()
        
        # Recommendations
        recommendations = self.analytics.get_recommendations()
        high_priority = recommendations[recommendations['priority'] == 'High'] if not recommendations.empty else pd.DataFrame()
        
        summary = {
            'report_type': 'executive_summary',
            'generated_at': datetime.now().isoformat(),
            'analysis_period': {
                'start': start_date,
                'end': end_date
            },
            'kpis': kpis,
            'top_buildings': rankings.to_dict('records') if not rankings.empty else [],
            'anomaly_summary': anomaly_analysis.get('summary', {}),
            'forecast_metrics': forecast_analysis.get('metrics', {}),
            'high_priority_recommendations': high_priority.to_dict('records') if not high_priority.empty else [],
            'total_recommendations': len(recommendations)
        }
        
        return summary

    def generate_building_report(self, building_id: str,
                                 start_date: Optional[str] = None,
                                 end_date: Optional[str] = None) -> Dict[str, Any]:
        """Generate detailed report for a specific building."""
        # Building consumption
        patterns = self.analytics.get_consumption_patterns(building_id, start_date, end_date)
        
        # Anomalies for this building
        anomaly_analysis = self.analytics.get_anomaly_analysis(building_id, start_date, end_date)
        
        # Forecasts for this building
        forecast_analysis = self.analytics.get_forecast_analysis(building_id=building_id)
        
        # Recommendations for this building
        recommendations = self.analytics.get_recommendations(building_id=building_id)
        
        report = {
            'report_type': 'building_detail',
            'building_id': building_id,
            'generated_at': datetime.now().isoformat(),
            'analysis_period': {
                'start': start_date,
                'end': end_date
            },
            'consumption_patterns': {
                'hourly': patterns['hourly'].to_dict('records') if not patterns['hourly'].empty else [],
                'daily': patterns['daily'].to_dict('records') if not patterns['daily'].empty else [],
                'monthly': patterns['monthly'].to_dict('records') if not patterns['monthly'].empty else [],
                'weekday_weekend': patterns['weekday_weekend'].to_dict('records') if not patterns['weekday_weekend'].empty else []
            },
            'anomalies': anomaly_analysis.get('anomalies', pd.DataFrame()).to_dict('records'),
            'anomaly_summary': anomaly_analysis.get('summary', {}),
            'forecasts': forecast_analysis.get('forecasts', pd.DataFrame()).to_dict('records'),
            'forecast_metrics': forecast_analysis.get('metrics', {}),
            'recommendations': recommendations.to_dict('records') if not recommendations.empty else []
        }
        
        return report

    def generate_data_quality_report(self) -> Dict[str, Any]:
        """Generate data quality report."""
        quality_stats = self.db.get_data_quality_stats()
        
        # Additional checks
        with self.db.get_connection() as conn:
            cursor = conn.cursor()
            
            # Check for gaps in data
            cursor.execute("""
                SELECT building_id, COUNT(*) as gaps
                FROM (
                    SELECT building_id, timestamp,
                           LAG(timestamp) OVER (PARTITION BY building_id ORDER BY timestamp) as prev_ts
                    FROM energy_readings
                )
                WHERE prev_ts IS NOT NULL 
                AND (julianday(timestamp) - julianday(prev_ts)) * 24 > 1.5
                GROUP BY building_id
            """)
            gaps = {row[0]: row[1] for row in cursor.fetchall()}
            quality_stats['data_gaps'] = gaps
            
            # Timestamp range per building
            cursor.execute("""
                SELECT building_id, MIN(timestamp), MAX(timestamp), COUNT(*)
                FROM energy_readings
                GROUP BY building_id
            """)
            quality_stats['building_coverage'] = {
                row[0]: {'start': row[1], 'end': row[2], 'count': row[3]}
                for row in cursor.fetchall()
            }
        
        report = {
            'report_type': 'data_quality',
            'generated_at': datetime.now().isoformat(),
            'statistics': quality_stats
        }
        
        return report

    def save_csv_report(self, report: Dict[str, Any], filename: str) -> str:
        """Save report as CSV (flattens nested structure)."""
        # For CSV, we'll save each section as a separate file
        base_path = self.output_dir / filename.replace('.csv', '')
        base_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = []
        
        def flatten_and_save(data: Any, prefix: str) -> None:
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                df = pd.DataFrame(data)
                filepath = base_path / f"{prefix}.csv"
                df.to_csv(filepath, index=False)
                saved_files.append(str(filepath))
            elif isinstance(data, dict):
                for key, value in data.items():
                    flatten_and_save(value, f"{prefix}_{key}")
        
        flatten_and_save(report, 'report')
        
        logger.info(f"CSV report saved to {base_path} ({len(saved_files)} files)")
        return str(base_path)

    def save_html_report(self, report: Dict[str, Any], filename: str) -> str:
        """Save report as HTML."""
        filepath = self.output_dir / filename
        
        html = self._generate_html(report)
        
        with open(filepath, 'w') as f:
            f.write(html)
        
        logger.info(f"HTML report saved to {filepath}")
        return str(filepath)

    def _generate_html(self, report: Dict[str, Any]) -> str:
        """Generate HTML report from dictionary."""
        html_parts = [
            "<!DOCTYPE html>",
            "<html>",
            "<head>",
            "<title>EnergySense Report</title>",
            "<style>",
            "body { font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }",
            "h1 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px; }",
            "h2 { color: #34495e; margin-top: 30px; }",
            "h3 { color: #7f8c8d; }",
            "table { border-collapse: collapse; width: 100%; margin: 20px 0; }",
            "th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }",
            "th { background-color: #3498db; color: white; }",
            "tr:nth-child(even) { background-color: #f2f2f2; }",
            ".kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 20px 0; }",
            ".kpi-card { background: #ecf0f1; padding: 20px; border-radius: 8px; border-left: 4px solid #3498db; }",
            ".kpi-value { font-size: 2em; font-weight: bold; color: #2c3e50; }",
            ".kpi-label { color: #7f8c8d; font-size: 0.9em; }",
            ".priority-high { border-left-color: #e74c3c; }",
            ".priority-medium { border-left-color: #f39c12; }",
            ".priority-low { border-left-color: #27ae60; }",
            ".footer { margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #7f8c8d; font-size: 0.8em; }",
            "</style>",
            "</head>",
            "<body>"
        ]
        
        # Title
        report_type = report.get('report_type', 'report').replace('_', ' ').title()
        html_parts.append(f"<h1>EnergySense - {report_type}</h1>")
        html_parts.append(f"<p>Generated: {report.get('generated_at', 'Unknown')}</p>")
        
        if 'analysis_period' in report:
            period = report['analysis_period']
            html_parts.append(f"<p>Analysis Period: {period.get('start', 'N/A')} to {period.get('end', 'N/A')}</p>")
        
        if 'building_id' in report:
            html_parts.append(f"<h2>Building: {report['building_id']}</h2>")
        
        # KPIs
        if 'kpis' in report:
            html_parts.append("<h2>Key Performance Indicators</h2>")
            html_parts.append("<div class='kpi-grid'>")
            for key, value in report['kpis'].items():
                if isinstance(value, (int, float)):
                    html_parts.append(f"""
                        <div class='kpi-card'>
                            <div class='kpi-value'>{value:,.2f}</div>
                            <div class='kpi-label'>{key.replace('_', ' ').title()}</div>
                        </div>
                    """)
            html_parts.append("</div>")
        
        # Top buildings
        if 'top_buildings' in report and report['top_buildings']:
            html_parts.append("<h2>Top Energy Consuming Buildings</h2>")
            df = pd.DataFrame(report['top_buildings'])
            html_parts.append(df.to_html(index=False, classes='table'))
        
        # Anomaly summary
        if 'anomaly_summary' in report and report['anomaly_summary']:
            html_parts.append("<h2>Anomaly Summary</h2>")
            summary = report['anomaly_summary']
            html_parts.append("<ul>")
            for key, value in summary.items():
                if key != 'by_building':
                    html_parts.append(f"<li><strong>{key.replace('_', ' ').title()}:</strong> {value}</li>")
            html_parts.append("</ul>")
            
            if 'by_building' in summary:
                html_parts.append("<h3>Anomalies by Building</h3>")
                df = pd.DataFrame(summary['by_building'])
                html_parts.append(df.to_html(index=False, classes='table'))
        
        # Recommendations
        if 'high_priority_recommendations' in report and report['high_priority_recommendations']:
            html_parts.append("<h2>High Priority Recommendations</h2>")
            for rec in report['high_priority_recommendations']:
                priority_class = f"priority-{rec.get('priority', '').lower()}"
                html_parts.append(f"""
                    <div class='kpi-card {priority_class}'>
                        <h3>{rec.get('building_id', 'N/A')}: {rec.get('pattern_detected', 'N/A')}</h3>
                        <p><strong>Type:</strong> {rec.get('recommendation_type', 'N/A')}</p>
                        <p><strong>Metric:</strong> {rec.get('supporting_metric', 'N/A')}</p>
                        <p>{rec.get('description', 'N/A')}</p>
                        <p><strong>Suggested:</strong> {rec.get('suggested_investigation', 'N/A')}</p>
                    </div>
                """)
        
        if 'recommendations' in report and report['recommendations']:
            html_parts.append("<h2>All Recommendations</h2>")
            for rec in report['recommendations']:
                priority_class = f"priority-{rec.get('priority', '').lower()}"
                html_parts.append(f"""
                    <div class='kpi-card {priority_class}'>
                        <h3>{rec.get('building_id', 'N/A')}: {rec.get('pattern_detected', 'N/A')}</h3>
                        <p><strong>Priority:</strong> {rec.get('priority', 'N/A')}</p>
                        <p><strong>Type:</strong> {rec.get('recommendation_type', 'N/A')}</p>
                        <p><strong>Metric:</strong> {rec.get('supporting_metric', 'N/A')}</p>
                        <p>{rec.get('description', 'N/A')}</p>
                        <p><strong>Suggested:</strong> {rec.get('suggested_investigation', 'N/A')}</p>
                    </div>
                """)
        
        # Data quality
        if 'statistics' in report:
            html_parts.append("<h2>Data Quality Statistics</h2>")
            stats = report['statistics']
            for key, value in stats.items():
                if isinstance(value, dict):
                    html_parts.append(f"<h3>{key.replace('_', ' ').title()}</h3>")
                    html_parts.append("<ul>")
                    for k, v in value.items():
                        html_parts.append(f"<li><strong>{k}:</strong> {v}</li>")
                    html_parts.append("</ul>")
                elif isinstance(value, (int, float, str)):
                    html_parts.append(f"<p><strong>{key.replace('_', ' ').title()}:</strong> {value}</p>")
        
        # Footer
        html_parts.append("""
            <div class='footer'>
                <p>EnergySense - Smart Building Energy Intelligence Platform</p>
                <p>This report was automatically generated. Data source: Building Data Genome Project 2 (BDG2).</p>
            </div>
        """)
        
        html_parts.extend(["</body>", "</html>"])
        
        return "\n".join(html_parts)

    def generate_all_reports(self, start_date: Optional[str] = None,
                             end_date: Optional[str] = None) -> Dict[str, str]:
        """Generate all standard reports."""
        generated = {}
        
        # Executive summary
        exec_summary = self.generate_executive_summary(start_date, end_date)
        generated['executive_summary_csv'] = self.save_csv_report(exec_summary, 'executive_summary.csv')
        generated['executive_summary_html'] = self.save_html_report(exec_summary, 'executive_summary.html')
        
        # Data quality
        quality_report = self.generate_data_quality_report()
        generated['data_quality_csv'] = self.save_csv_report(quality_report, 'data_quality.csv')
        generated['data_quality_html'] = self.save_html_report(quality_report, 'data_quality.html')
        
        # Building reports
        building_consumption = self.analytics.get_building_consumption(start_date, end_date)
        if not building_consumption.empty:
            for _, row in building_consumption.head(5).iterrows():  # Top 5 buildings
                building_id = row['building_id']
                building_report = self.generate_building_report(building_id, start_date, end_date)
                generated[f'{building_id}_csv'] = self.save_csv_report(building_report, f'building_{building_id}.csv')
                generated[f'{building_id}_html'] = self.save_html_report(building_report, f'building_{building_id}.html')
        
        return generated

    def close(self):
        """Close database connections."""
        self.db.close()


def main():
    """Main function for command-line usage."""
    logging.basicConfig(level=logging.INFO)
    generator = ReportGenerator()
    
    reports = generator.generate_all_reports()
    print("Generated reports:")
    for name, path in reports.items():
        print(f"  {name}: {path}")
    
    generator.close()


if __name__ == "__main__":
    main()