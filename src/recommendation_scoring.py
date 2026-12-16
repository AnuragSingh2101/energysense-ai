#!/usr/bin/env python
"""
Phase 5: Recommendation Scoring for EnergySense AI

Implements a transparent priority scoring mechanism for energy optimization
recommendations. Priority is an operational review ranking, not financial savings.
Confidence is evidence completeness and reliability, not a calibrated probability.
"""
import numpy as np
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


# Scoring weights for different factors
SCORING_WEIGHTS = {
    "magnitude": 0.25,
    "persistence": 0.20,
    "detection_methods": 0.15,
    "forecast_impact": 0.15,
    "anomaly_severity": 0.10,
    "data_quality": 0.10,
}


def calculate_priority_score(
    rec: Dict[str, Any],
    weights: Dict[str, float] = None
) -> float:
    """Calculate a numerical priority score for a recommendation."""
    if weights is None:
        weights = SCORING_WEIGHTS
    
    score = 0.0
    
    # Magnitude of consumption deviation (0-1)
    magnitude = _calculate_magnitude_score(rec)
    score += weights.get("magnitude", 0.25) * magnitude
    
    # Persistence of the pattern (0-1)
    persistence = _calculate_persistence_score(rec)
    score += weights.get("persistence", 0.20) * persistence
    
    # Number of supporting detection methods (0-1)
    methods = _calculate_detection_methods_score(rec)
    score += weights.get("detection_methods", 0.15) * methods
    
    # Forecasted demand impact (0-1)
    forecast = _calculate_forecast_impact_score(rec)
    score += weights.get("forecast_impact", 0.15) * forecast
    
    # Anomaly severity (0-1)
    anomaly = _calculate_anomaly_severity_score(rec)
    score += weights.get("anomaly_severity", 0.10) * anomaly
    
    # Data quality and evidence completeness (0-1)
    data_quality_val = _calculate_data_quality_score_val(rec)
    score += weights.get("data_quality", 0.10) * data_quality_val
    
    # Cap at 1.0
    return round(min(score, 1.0), 3)


def _calculate_magnitude_score(rec: Dict) -> float:
    """Score based on how much consumption deviates from baseline."""
    evidence = rec.get("supporting_evidence", {})
    opp_type = rec.get("opportunity_type", "")
    
    if "high_energy_intensity" in opp_type:
        exceed_pct = evidence.get("exceeds_baseline_by_pct", 0)
        return min(exceed_pct / 200, 1.0)
    elif "overnight_consumption" in opp_type:
        overnight_pct = evidence.get("overnight_fraction_pct", 0)
        return min(overnight_pct / 50, 1.0)
    elif "peak_demand" in opp_type:
        ratio = evidence.get("peak_to_offpeak_ratio", 1)
        return min((ratio - 1) / 1.5, 1.0)
    elif "persistent_high_consumption" in opp_type:
        exceed_pct = evidence.get("consumption_exceeds_baseline_by_pct", 0)
        return min(exceed_pct / 150, 1.0)
    elif "forecasted_demand_increase" in opp_type:
        ratio = evidence.get("increase_ratio", 1)
        return min((ratio - 1) / 0.5, 1.0)
    elif "consumption_variability" in opp_type:
        exceeds_pct = evidence.get("exceeds_threshold_by_pct", 0)
        return min(exceeds_pct / 100, 1.0)
    elif "repeated_anomalies" in opp_type:
        n_events = evidence.get("n_anomaly_events", 0)
        return min(n_events / 10, 1.0)
    else:
        return 0.5


def _calculate_persistence_score(rec: Dict) -> float:
    """Score based on how long/consistent the pattern is."""
    evidence = rec.get("supporting_evidence", {})
    opp_type = rec.get("opportunity_type", "")
    
    if "persistent_high_consumption" in opp_type:
        return 0.7
    elif "overnight_consumption" in opp_type:
        return 0.8
    elif "peak_demand" in opp_type:
        return 0.7
    elif "repeated_anomalies" in opp_type:
        n_events = evidence.get("n_anomaly_events", 0)
        return min(n_events / 5, 1.0)
    elif "consumption_variability" in opp_type:
        return 0.5
    else:
        return 0.5


def _calculate_detection_methods_score(rec: Dict) -> float:
    """Score based on number of independent detection methods."""
    evidence = rec.get("supporting_evidence", {})
    opp_type = rec.get("opportunity_type", "")
    
    linked_to_anomalies = evidence.get("linked_to_anomaly_events", False)
    linked_to_forecast = evidence.get("linked_to_forecast_signal", False)
    
    n_methods = sum([linked_to_anomalies, linked_to_forecast])
    
    if n_methods >= 2:
        return 1.0
    elif n_methods == 1:
        return 0.5
    else:
        return 0.2


def _calculate_forecast_impact_score(rec: Dict) -> float:
    """Score based on forecasted demand impact."""
    evidence = rec.get("supporting_evidence", {})
    opp_type = rec.get("opportunity_type", "")
    
    if "forecasted_demand_increase" in opp_type:
        ratio = evidence.get("increase_ratio", 1)
        return min(ratio / 1.5, 1.0)
    elif "peak_demand" in opp_type:
        ratio = evidence.get("peak_to_offpeak_ratio", 1)
        return min((ratio - 1) / 1.5, 1.0)
    else:
        return 0.3


def _calculate_anomaly_severity_score(rec: Dict) -> float:
    """Score based on anomaly severity."""
    evidence = rec.get("supporting_evidence", {})
    opp_type = rec.get("opportunity_type", "")
    
    if "repeated_anomalies" in opp_type:
        severity = evidence.get("max_anomaly_severity", "low")
        severity_scores = {"low": 0.3, "medium": 0.6, "high": 1.0}
        return severity_scores.get(severity, 0.3)
    else:
        return 0.3


def _calculate_data_quality_score_val(rec: Dict) -> float:
    """Score based on evidence completeness and data quality."""
    evidence = rec.get("supporting_evidence", {})
    measured = rec.get("measured_values", {})
    baseline = rec.get("baseline_values", {})
    
    score = 0.0
    checks = 0
    
    import numpy
    if measured and any(
        v is not None and not (isinstance(v, float) and numpy.isnan(v))
        for v in measured.values()
    ):
        score += 1.0
    checks += 1
    
    if baseline and any(
        v is not None and not (isinstance(v, float) and numpy.isnan(v))
        for v in baseline.values()
    ):
        score += 1.0
    checks += 1
    
    if evidence and len(evidence) >= 3:
        score += 1.0
    checks += 1
    
    if rec.get("priority") and rec.get("confidence"):
        score += 1.0
    checks += 1
    
    return score / checks if checks > 0 else 0.5


def assign_priority_category(
    score: float,
    thresholds: Dict[str, float] = None
) -> str:
    """Convert numerical priority score to categorical priority."""
    if thresholds is None:
        thresholds = {"critical": 0.8, "high": 0.6, "medium": 0.3, "low": 0.0}
    
    if score >= thresholds.get("critical", 0.8):
        return "critical"
    elif score >= thresholds.get("high", 0.6):
        return "high"
    elif score >= thresholds.get("medium", 0.3):
        return "medium"
    else:
        return "low"


def score_recommendations(
    all_recommendations: Dict[str, List[Dict[str, any]]],
    weights: Dict[str, float] = None
) -> Dict[str, any]:
    """Score all recommendations and assign priority categories."""
    scored = {}
    
    for building_id, recs in all_recommendations.items():
        scored[building_id] = []
        for rec in recs:
            numerical_score = calculate_priority_score(rec, weights)
            priority_category = assign_priority_category(numerical_score)
            
            rec["_priority_score"] = numerical_score
            rec["_priority_category"] = priority_category
            
            scored[building_id].append(rec)
    
    total = sum(len(recs) for recs in scored.values())
    priority_dist = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    type_dist = {}
    
    for building_id, recs in scored.items():
        for rec in recs:
            pc = rec.get("_priority_category", "low")
            priority_dist[pc] = priority_dist.get(pc, 0) + 1
            ot = rec.get("opportunity_type", "unknown")
            type_dist[ot] = type_dist.get(ot, 0) + 1
    
    return {
        "scored_recommendations": scored,
        "total_scored": total,
        "priority_distribution": priority_dist,
        "type_distribution": type_dist,
        "scoring_weights": {k: round(v, 3) for k, v in (weights or SCORING_WEIGHTS).items()},
    }