#!/usr/bin/env python
"""
Phase 5: Energy Optimization Recommendation Generation Pipeline

The main script that orchestrates the complete recommendation generation process:
1. Load validated building analytics
2. Load anomaly predictions and events
3. Load forecasting outputs
4. Generate optimization features
5. Evaluate all applicable rules
6. Generate evidence-backed recommendations
7. Calculate priorities and confidence indicators
8. Persist recommendations
9. Export recommendations as CSV
10. Generate summary reports
"""

import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from src.optimization_features import generate_optimization_features
from src.optimization_rules import evaluate_all_rules, deduplicate_recommendations
from src.recommendation_engine import (
    generate_recommendations_for_building,
    generate_all_building_recommendations,
    generate_recommendation_summary_report,
    count_recommendations_by_priority,
    count_recommendations_by_type,
    count_recommendations_by_confidence,
)
from src.recommendation_scoring import score_recommendations
from src.recommendation_storage import RecommendationDB


def main():
    """Main entry point for recommendation generation."""
    print("=" * 60)
    print("ENERGYSENSE AI - Phase 5: Recommendation Engine")
    print("=" * 60)
    print()
    
    # Ensure output directories exist
    output_dir = Path("reports/optimization")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "csv").mkdir(parents=True, exist_ok=True)
    
    db_path = "data/processed/energysense.db"
    
    # Check data availability
    print("Checking data availability...")
    
    # Check energy readings
    import sqlite3
    conn = sqlite3.connect(db_path)
    try:
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM energy_readings")
        total_readings = c.fetchone()[0]
        print(f"  Energy readings: {total_readings:,}")
        
        c.execute("SELECT COUNT(DISTINCT building_id) FROM energy_readings")
        n_buildings = c.fetchone()[0]
        print(f"  Buildings: {n_buildings}")
        
        # Get building IDs
        c.execute("SELECT building_id FROM energy_readings GROUP BY building_id")
        building_ids = [row[0] for row in c.fetchall()]
        print(f"  Building IDs: {building_ids}")
    finally:
        conn.close()
    
    print()
    
    # Step 1: Generate optimization features for all buildings
    print("=" * 60)
    print("Step 1: Generating optimization features")
    print("=" * 60)
    print()
    
    all_features = {}
    for bldg_id in building_ids:
        features = generate_optimization_features(bldg_id, db_path)
        if features:
            all_features[bldg_id] = features
    
    print(f"  Generated features for {len(all_features)} buildings")
    print()
    
    # Step 2: Generate recommendations for all buildings
    print("=" * 60)
    print("Step 2: Generating recommendations")
    print("=" * 60)
    print()
    
    # Generate recommendations
    all_recommendations = generate_all_building_recommendations(
        building_ids, db_path
    )
    
    # Count total
    total_recs = sum(len(recs) for recs in all_recommendations.values())
    print(f"  Total recommendations generated: {total_recs}")
    print()
    
    # Step 3: Score recommendations
    print("=" * 60)
    print("Step 3: Scoring and prioritizing recommendations")
    print("=" * 60)
    print()
    
    # Convert to dict format for scoring
    rec_dicts = {}
    for bldg_id, recs in all_recommendations.items():
        rec_dicts[bldg_id] = [rec.to_dict() for rec in recs]
    
    # Score
    scored = score_recommendations(rec_dicts)
    
    print(f"  Total scored: {scored['total_scored']}")
    print(f"  Priority distribution: {scored['priority_distribution']}")
    print(f"  Type distribution: {scored['type_distribution']}")
    print()
    
    # Step 4: Persist recommendations to database
    print("=" * 60)
    print("Step 4: Persisting recommendations")
    print("=" * 60)
    print()
    
    db = RecommendationDB(db_path)
    
    # Persist all recommendations
    persisted_count = 0
    for bldg_id, recs in all_recommendations.items():
        for rec in recs:
            # Convert to dict for storage
            rec_dict = rec.to_dict()
            
            # Persist
            rec_id = db.create(
                building_id=rec.building_id,
                opportunity_type=rec.opportunity_type,
                title=rec.title,
                description=rec.description,
                recommended_action=rec.recommended_action,
                supporting_evidence=rec.supporting_evidence,
                measured_values=rec.measured_values,
                baseline_values=rec.baseline_values,
                priority=rec.priority,
                confidence=rec.confidence,
                related_anomaly_event_ids=rec.related_anomaly_event_ids,
            )
            
            if rec_id:
                persisted_count += 1
    
    print(f"  Persisted {persisted_count} recommendations to database")
    print()
    
    # Step 5: Export to CSV
    print("=" * 60)
    print("Step 5: Exporting to CSV")
    print("=" * 60)
    print()
    
    # Export all recommendations to CSV
    all_recs_flat = []
    for bldg_id, recs in all_recommendations.items():
        for rec in recs:
            rec_dict = rec.to_dict()
            rec_dict["building_id"] = rec.building_id
            all_recs_flat.append(rec_dict)
    
    if all_recs_flat:
        df = pd.DataFrame(all_recs_flat)
        csv_path = "data/processed/energy_recommendations.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Exported {len(df)} recommendations to {csv_path}")
    
    # Also export per-building summary
    building_summaries = []
    for bldg_id in all_recommendations.keys():
        recs = all_recommendations[bldg_id]
        priority_counts = {}
        type_counts = {}
        for rec in recs:
            p = rec.priority.lower()
            priority_counts[p] = priority_counts.get(p, 0) + 1
            t = rec.opportunity_type
            type_counts[t] = type_counts.get(t, 0) + 1
        
        building_summaries.append({
            "building_id": bldg_id,
            "total_recommendations": len(recs),
            "critical": priority_counts.get("critical", 0),
            "high": priority_counts.get("high", 0),
            "medium": priority_counts.get("medium", 0),
            "low": priority_counts.get("low", 0),
            "peak_demand": type_counts.get("peak_demand", 0),
            "overnight_consumption": type_counts.get("high_overnight_consumption", 0),
            "energy_intensity": type_counts.get("high_energy_intensity", 0),
            "repeated_anomalies": type_counts.get("repeated_anomalies", 0),
            "forecasted_increase": type_counts.get("forecasted_demand_increase", 0),
            "consumption_variability": type_counts.get("consumption_variability", 0),
        })
    
    summary_csv_path = "reports/optimization/csv/building_recommendation_summary.csv"
    summary_df = pd.DataFrame(building_summaries)
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"  Exported building summary to {summary_csv_path}")
    print()
    
    # Step 6: Generate summary report
    print("=" * 60)
    print("Step 6: Generating summary report")
    print("=" * 60)
    print()
    
    # Generate markdown report
    report_md = generate_recommendation_summary_report(all_recommendations)
    report_path = "reports/optimization/recommendation_report.md"
    with open(report_path, "w") as f:
        f.write(report_md)
    print(f"  Generated report: {report_path}")
    print()
    
    # Print summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Buildings analyzed: {len(all_recommendations)}")
    print(f"Total recommendations: {total_recs}")
    print(f"  - Critical: {scored['priority_distribution'].get('critical', 0)}")
    print(f"  - High: {scored['priority_distribution'].get('high', 0)}")
    print(f"  - Medium: {scored['priority_distribution'].get('medium', 0)}")
    print(f"  - Low: {scored['priority_distribution'].get('low', 0)}")
    print()
    print("Output files:")
    print(f"  - {csv_path}")
    print(f"  - {summary_csv_path}")
    print(f"  - {report_path}")
    print(f"  - Database: {db.db_path}")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())