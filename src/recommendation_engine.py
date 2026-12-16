#!/usr/bin/env python
"""
Phase 5: Recommendation Engine for EnergySense AI

Generates evidence-backed energy optimization recommendations based on
building consumption analysis, anomaly detection, forecasting results,
and building metadata.

Each recommendation contains full evidence, supporting values, priority,
and confidence indicators.
"""
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

from src.optimization_rules import evaluate_all_rules, deduplicate_recommendations
from src.optimization_features import generate_optimization_features


class Recommendation:
    """Represents a single energy optimization recommendation."""
    def __init__(
        self,
        building_id: str,
        opportunity_type: str,
        title: str,
        description: str,
        recommended_action: str,
        supporting_evidence: Dict[str, any],
        measured_values: Dict[str, any],
        baseline_values: Dict[str, any],
        priority: str,
        confidence: str,
        generated_at: Optional[datetime] = None,
        related_anomaly_event_ids: Optional[List[str]] = None,
    ):
        self.recommendation_id = str(uuid.uuid4())
        self.building_id = building_id
        self.opportunity_type = opportunity_type
        self.title = title
        self.description = description
        self.recommended_action = recommended_action
        self.supporting_evidence = supporting_evidence
        self.measured_values = measured_values
        self.baseline_values = baseline_values
        self.priority = priority
        self.confidence = confidence
        self.generated_at = generated_at or datetime.now(timezone.utc)
        self.related_anomaly_event_ids = related_anomaly_event_ids or []

    def to_dict(self) -> Dict[str, any]:
        """Convert recommendation to dictionary for serialization."""
        return {
            "recommendation_id": self.recommendation_id,
            "building_id": self.building_id,
            "opportunity_type": self.opportunity_type,
            "title": self.title,
            "description": self.description,
            "recommended_action": self.recommended_action,
            "supporting_evidence": self.supporting_evidence,
            "measured_values": self.measured_values,
            "baseline_values": self.baseline_values,
            "priority": self.priority,
            "confidence": self.confidence,
            "generated_at": self.generated_at.isoformat(),
            "related_anomaly_event_ids": self.related_anomaly_event_ids,
        }


def _get_recommended_action(
    opportunity_type: str,
    rec_dict: Dict[str, any],
    features: Dict[str, any]
) -> str:
    "Generate recommended action based on opportunity type and evidence."
    category = features.get("building_category", "unknown")
    building_id = features.get("building_id", rec_dict.get("building_id", "unknown"))

    actions = {
        "persistent_high_consumption": (
            f"Investigate operational patterns and equipment schedules for "
            f"{category} building {building_id}. Review HVAC setpoints, "
            f"lighting controls, and occupancy-based scheduling. Consider "
            f"energy audit to identify root causes of elevated consumption."
        ),
        "high_overnight_consumption": (
            f"Inspect building systems operating during overnight hours (10PM-6AM) "
            f"for {category} building {building_id}. Check lighting, "
            f"HVAC, and equipment schedules. Verify no equipment is running "
            f"unnecessarily during non-operating hours."
        ),
        "peak_demand": (
            f"Review load management strategies for {category} building {building_id} "
            f"during high-demand periods. Explore demand response opportunities, "
            f"load shifting, or equipment optimization to reduce "
            f"peak consumption."
        ),
        "repeated_anomalies": (
            f"Investigate building systems associated with repeated unusual consumption "
            f"events for {category} building {building_id}. Check "
            f"faulty sensors, equipment malfunctions, or control system issues. "
            f"Review anomaly event details for patterns and timestamps."
        ),
        "high_energy_intensity": (
            f"Review energy efficiency measures for {category} building {building_id} "
            f"including HVAC optimization, lighting upgrades, and insulation improvement. "
            f"Consider energy audit focused on per-square-meter performance."
        ),
        "forecasted_demand_increase": (
            f"Prepare for increased energy demand at {category} building {building_id}. "
            f"Review capacity planning, consider load management, and evaluate "
            f"whether operational adjustments are needed ahead of forecasted peak."
        ),
        "consumption_variability": (
            f"Investigate causes of volatile consumption patterns at "
            f"{category} building {building_id}. Check occupancy "
            f"schedules, control system functionality, and equipment operation. "
            f"Consider stabilizing controls or demand-side management."
        ),
    }

    return actions.get(
        opportunity_type,
        f"Review energy consumption patterns for {category} building {building_id}."
    )


def generate_recommendations_for_building(
    building_id: str,
    db_path: str = "data/processed/energysense.db",
    include_anomalies: bool = True,
    include_forecasts: bool = True,
) -> List[Recommendation]:
    """Generate all optimization recommendations for a building."""
    features = {"building_id": building_id}
    from src.optimization_features import generate_optimization_features
    feats = generate_optimization_features(building_id, db_path, include_anomalies, include_forecasts)
    if feats:
        features.update(feats)

    from src.optimization_rules import evaluate_all_rules
    building_meta = {}
    recs_raw = evaluate_all_rules(features, building_meta)

    from src.optimization_rules import deduplicate_recommendations
    deduped = deduplicate_recommendations(recs_raw)

    recommendations = []
    for rec_dict in deduped:
        recommended_action = _get_recommended_action(
            rec_dict["opportunity_type"],
            rec_dict,
            features
        )

        rec = Recommendation(
            building_id=building_id,
            opportunity_type=rec_dict["opportunity_type"],
            title=rec_dict["title"],
            description=rec_dict["description"],
            recommended_action=recommended_action,
            supporting_evidence=rec_dict["supporting_evidence"],
            measured_values=rec_dict["measured_values"],
            baseline_values=rec_dict["baseline_values"],
            priority=rec_dict["priority"],
            confidence=rec_dict["confidence"],
            related_anomaly_event_ids=rec_dict.get("related_anomaly_event_ids", []),
        )
        recommendations.append(rec)

    return recommendations


def generate_all_building_recommendations(
    building_ids: List[str],
    db_path: str = "data/processed/energysense.db",
    include_anomalies: bool = True,
    include_forecasts: bool = True,
) -> Dict[str, List[Recommendation]]:
    """Generate recommendations for multiple buildings."""
    all_recommendations = {}

    for bldg_id in building_ids:
        recs = generate_recommendations_for_building(
            bldg_id, db_path, include_anomalies, include_forecasts
        )
        all_recommendations[bldg_id] = recs

    return all_recommendations


def count_recommendations_by_priority(
    all_recommendations: Dict[str, List[Recommendation]]
) -> Dict[str, int]:
    """Count recommendations by priority level."""
    counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for bldg_id, recs in all_recommendations.items():
        for rec in recs:
            p = rec.priority.lower()
            if p in counts:
                counts[p] += 1
    return counts


def count_recommendations_by_type(
    all_recommendations: Dict[str, List[Recommendation]]
) -> Dict[str, int]:
    """Count recommendations by opportunity type."""
    counts = {}
    for bldg_id, recs in all_recommendations.items():
        for rec in recs:
            t = rec.opportunity_type
            counts[t] = counts.get(t, 0) + 1
    return counts


def count_recommendations_by_confidence(
    all_recommendations: Dict[str, List[Recommendation]]
) -> Dict[str, int]:
    """Count recommendations by confidence level."""
    counts = {"high": 0, "medium": 0, "low": 0}
    for bldg_id, recs in all_recommendations.items():
        for rec in recs:
            c = rec.confidence.lower()
            if c in counts:
                counts[c] += 1
    return counts


def generate_recommendation_summary_report(
    all_recommendations: Dict[str, List[Recommendation]]
) -> str:
    """Generate a markdown summary report of all recommendations."""
    lines = []

    total_recs = sum(len(recs) for recs in all_recommendations.values())
    lines.append("# Energy Optimization Recommendations Summary")
    lines.append(f"**Total buildings analyzed:** {len(all_recommendations)}")
    lines.append(f"**Total recommendations generated:** {total_recs}")
    lines.append("")

    priority_counts = count_recommendations_by_priority(all_recommendations)
    lines.append("## Recommendations by Priority")
    for priority in ["critical", "high", "medium", "low"]:
        count = priority_counts.get(priority, 0)
        lines.append("- **%s:** %d" % (priority.capitalize(), count))
    lines.append("")

    type_counts = count_recommendations_by_type(all_recommendations)
    lines.append("## Recommendations by Opportunity Type")
    for opp_type, count in sorted(type_counts.items()):
        lines.append("- **%s:** %d" % (opp_type.replace('_', ' ').title(), count))
    lines.append("")

    lines.append("## Recommendations per Building")
    for bldg_id in sorted(all_recommendations.keys()):
        recs = all_recommendations[bldg_id]
        lines.append("### %s" % bldg_id)
        lines.append("- %d recommendation(s)" % len(recs))
        for rec in recs:
            lines.append("  - **%s** priority: %s" % (rec.priority.capitalize(), rec.title))
        lines.append("")

    lines.append("## Sample Recommendations")
    sample_count = 0
    for bldg_id, recs in sorted(all_recommendations.items()):
        for rec in recs:
            if sample_count < 3:
                lines.append("- **%s** (%s): %s" % (bldg_id, rec.opportunity_type, rec.title))
                sample_count += 1
            else:
                break
        if sample_count >= 3:
            break

    lines.append("")
    lines.append(
        "*Note: Recommendations are opportunities for investigation and validation, "
        "not verified energy-saving interventions.*"
    )

    return "\n".join(lines)