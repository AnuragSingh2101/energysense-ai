#!/usr/bin/env python
"""
Phase 5: Optimization Rules for EnergySense AI

Implement configurable rules to identify potential energy optimization 
opportunities based on building consumption patterns, anomaly detection 
results, forecasting outputs, and building metadata.

RULE A: Persistent high energy consumption
RULE B: High overnight consumption
RULE C: Peak demand opportunity
RULE D: Repeated anomalies
RULE E: High energy intensity
RULE F: Forecasted demand increase
RULE G: Consumption variability
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
import logging

logger = logging.getLogger(__name__)


# Configurable thresholds
HIGH_CONSUMPTION_MULTIPLIER = 1.5
OVERIGHT_FRACTION_THRESHOLD = 0.20
OVERIGHT_KWH_PER_HOUR_THRESHOLD = 5.0
PEAK_TO_OFFPEAK_RATIO = 1.5
MIN_ANOMALY_EVENTS = 3
MIN_HIGH_SEVERITY_EVENTS = 1
ENERGY_INTENSITY_OFFICE = 5.0
ENERGY_INTENSITY_EDUCATION = 3.0
ENERGY_INTENSITY_PARKING = 8.0
FORECAST_INCREASE_MULTIPLIER = 1.3
FORECAST_TREND_R2_THRESHOLD = 0.3
CV_THRESHOLD = 0.4


class OptimizationRule:
    """Base class for an optimization rule."""

    def __init__(self, rule_id: str, name: str, description: str):
        self.rule_id = rule_id
        self.name = name
        self.description = description
        self.enabled = True

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        raise NotImplementedError("Subclasses must implement evaluate()")


# RULE A: Persistent high energy consumption
class RuleAPersistentHighConsumption(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_A",
            name="Persistent High Energy Consumption",
            description="Building has consistently high consumption relative to "
                        "comparable buildings in the same category."
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        avg_consumption = features.get("avg_consumption_kwh")
        category = features.get("building_category", "unknown")

        if np.isnan(avg_consumption) or avg_consumption is None:
            return None

        if category.lower() == "office":
            threshold = HIGH_CONSUMPTION_MULTIPLIER * 200
        elif category.lower() in ["education", "college/university"]:
            threshold = HIGH_CONSUMPTION_MULTIPLIER * 150
        elif category.lower() == "public services":
            threshold = HIGH_CONSUMPTION_MULTIPLIER * 100
        elif category.lower() == "lodging/residential":
            threshold = HIGH_CONSUMPTION_MULTIPLIER * 120
        elif category.lower() == "parking":
            threshold = HIGH_CONSUMPTION_MULTIPLIER * 80
        else:
            threshold = HIGH_CONSUMPTION_MULTIPLIER * 150

        if avg_consumption > threshold:
            exceed_pct = (avg_consumption / threshold - 1) * 100
            return {
                "opportunity_type": "persistent_high_consumption",
                "rule_id": self.rule_id,
                "title": f"Persistent High Consumption - {category.title()}",
                "description": (
                    f"Building has average consumption of {avg_consumption:.1f} kWh, "
                    f"which exceeds the expected baseline for {category} buildings. "
                    f"This pattern suggests potential for consumption reduction "
                    f"through operational adjustments or equipment review."
                ),
                "supporting_evidence": {
                    "avg_consumption_kwh": round(avg_consumption, 2),
                    "threshold_kwh": round(threshold, 2),
                    "consumption_exceeds_baseline_by_pct": round(exceed_pct, 1),
                    "building_category": category,
                },
                "baseline_values": {
                    "expected_avg_kwh": round(threshold, 2),
                    "assumption": f"{category} building baseline",
                },
                "measured_values": {
                    "actual_avg_kwh": round(avg_consumption, 2),
                },
                "priority": self._calculate_priority(avg_consumption, threshold),
                "confidence": "medium",
            }
        return None

    def _calculate_priority(self, avg_consumption, threshold):
        ratio = avg_consumption / threshold
        if ratio >= 2.0:
            return "critical"
        elif ratio >= 1.5:
            return "high"
        elif ratio >= 1.2:
            return "medium"
        else:
            return "low"


# RULE B: High overnight consumption
class RuleBHighOvernightConsumption(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_B",
            name="High Overnight Consumption",
            description="Unusual electricity usage during overnight hours "
                        "(typically 10PM-6AM).",
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        overnight_fraction = features.get("overnight_fraction_pct", np.nan)
        avg_consumption = features.get("avg_consumption_kwh")
        category = features.get("building_category", "unknown")

        if np.isnan(overnight_fraction) or avg_consumption is None:
            return None

        if overnight_fraction < OVERIGHT_FRACTION_THRESHOLD * 100:
            return None

        expected_higher_overnight = category.lower() in ["lodging/residential"]

        if expected_higher_overnight and overnight_fraction < 30:
            return None

        overnight_kwh = features.get("overnight_consumption_kwh", 0)

        if overnight_kwh > OVERIGHT_KWH_PER_HOUR_THRESHOLD * 8:
            severity = "high"
        elif overnight_kwh > OVERIGHT_KWH_PER_HOUR_THRESHOLD * 4:
            severity = "medium"
        else:
            severity = "low"

        return {
            "opportunity_type": "high_overnight_consumption",
            "rule_id": self.rule_id,
            "title": f"High Overnight Consumption - {category.title()}",
            "description": (
                f"Building consumes {overnight_kwh:.1f} kWh during overnight hours "
                f"(10PM-6AM), representing {overnight_fraction:.1f}% of total daily "
                f"consumption of {features.get('avg_consumption_kwh', 0):.1f} kWh. "
                f"This may indicate lighting, HVAC, or equipment running unnecessarily "
                f"during non-operating hours."
            ),
            "supporting_evidence": {
                "overnight_consumption_kwh": round(overnight_kwh, 2),
                "total_daily_consumption_kwh": round(avg_consumption, 2),
                "overnight_fraction_pct": round(overnight_fraction, 1),
                "night_hours": "10PM-6AM",
                "nightly_avg_kwh": round(overnight_kwh / 8, 2) if overnight_kwh > 0 else 0,
                "building_category": category,
            },
            "baseline_values": {
                "expected_overnight_fraction_pct": round(OVERIGHT_FRACTION_THRESHOLD * 100, 1),
                "assumption": "Standard operating hours 10PM-6AM",
            },
            "measured_values": {
                "actual_overnight_kwh": round(overnight_kwh, 2),
                "actual_total_daily_kwh": round(avg_consumption, 2),
            },
            "priority": self._calculate_priority(overnight_fraction, severity),
            "confidence": "high" if severity == "high" else "medium",
        }

    def _calculate_priority(self, overnight_fraction, severity):
        if severity == "high" or overnight_fraction >= 30:
            return "high"
        elif severity == "medium" or overnight_fraction >= 20:
            return "medium"
        else:
            return "low"


# RULE C: Peak demand opportunity
class RuleCPeakDemandOpportunity(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_C",
            name="Peak Demand Opportunity",
            description="Building has recurring high-demand periods with "
                        "forecasted upcoming peaks.",
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        peak_consumption = features.get("peak_consumption_kwh")
        off_peak_avg = features.get("off_peak_avg_kwh")
        forecast_peak = features.get("forecasted_peak_kwh")
        category = features.get("building_category", "unknown")

        if peak_consumption is None or off_peak_avg is None:
            return None

        if off_peak_avg == 0 or (isinstance(off_peak_avg, float) and np.isnan(off_peak_avg)):
            return None

        peak_to_offpeak_ratio = peak_consumption / off_peak_avg

        if peak_to_offpeak_ratio < PEAK_TO_OFFPEAK_RATIO:
            return None

        forecast_signal = forecast_peak is not None and not (isinstance(forecast_peak, float) and np.isnan(forecast_peak))

        if forecast_signal:
            desc = (
                f"Building has peak consumption of {peak_consumption:.1f} kWh, "
                f"which is {peak_to_offpeak_ratio:.1f}x the off-peak average of "
                f"{off_peak_avg:.1f} kWh. "
                f"Forecast indicates an upcoming peak period. "
                f"High-demand periods present opportunities for load shifting, "
                f"demand response, or equipment optimization."
            )
        else:
            desc = (
                f"Building has peak consumption of {peak_consumption:.1f} kWh, "
                f"which is {peak_to_offpeak_ratio:.1f}x the off-peak average of "
                f"{off_peak_avg:.1f} kWh. "
                f"High-demand periods present opportunities for load shifting, "
                f"equipment optimization, or demand side management."
            )

        return {
            "opportunity_type": "peak_demand",
            "rule_id": self.rule_id,
            "title": f"Peak Demand Opportunity - {category.title()}",
            "description": desc,
            "supporting_evidence": {
                "peak_consumption_kwh": round(peak_consumption, 2),
                "off_peak_avg_kwh": round(off_peak_avg, 2),
                "peak_to_offpeak_ratio": round(peak_to_offpeak_ratio, 2),
                "peak_hour": features.get("peak_hour"),
                "forecasted_peak_kwh": round(forecast_peak, 2) if forecast_signal else None,
                "building_category": category,
            },
            "baseline_values": {
                "expected_peak_to_offpeak_ratio": PEAK_TO_OFFPEAK_RATIO,
                "assumption": "Normal operating patterns",
            },
            "measured_values": {
                "actual_peak_kwh": round(peak_consumption, 2),
                "actual_offpeak_avg_kwh": round(off_peak_avg, 2),
            },
            "priority": self._calculate_priority(peak_to_offpeak_ratio, forecast_signal),
            "confidence": "medium" if forecast_signal else "low",
        }

    def _calculate_priority(self, ratio, forecast_signal):
        if ratio >= 2.5 or (ratio >= 1.8 and forecast_signal):
            return "high"
        elif ratio >= 1.5 or forecast_signal:
            return "medium"
        else:
            return "low"


# RULE D: Repeated anomalies
class RuleDRepeatedAnomalies(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_D",
            name="Repeated Anomaly Events",
            description="Building has recurring unusual consumption events "
                        "that warrant investigation.",
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        n_anomaly_events = features.get("n_anomaly_events", 0)
        max_anomaly_severity = features.get("max_anomaly_severity", "none")
        n_anomalies = features.get("n_anomalies", 0)

        events_met = n_anomaly_events >= MIN_ANOMALY_EVENTS
        severity_met = max_anomaly_severity in ["high", "medium"] and n_anomaly_events >= MIN_HIGH_SEVERITY_EVENTS

        if not events_met and not severity_met:
            return None

        if n_anomaly_events >= 5 or max_anomaly_severity == "high":
            severity = "high"
        elif n_anomaly_events >= 3 or max_anomaly_severity == "medium":
            severity = "medium"
        else:
            severity = "low"

        return {
            "opportunity_type": "repeated_anomalies",
            "rule_id": self.rule_id,
            "title": f"Repeated Anomaly Events - {features.get('building_category', 'Unknown').title()}",
            "description": (
                f"Building has {n_anomaly_events} anomaly event(s) detected, "
                f"with {n_anomalies} total anomalous readings. "
                f"Maximum anomaly severity: {max_anomaly_severity}. "
                f"Repeated unusual patterns suggest potential equipment issues, "
                f"faulty sensors, or operational problems requiring investigation."
            ),
            "supporting_evidence": {
                "n_anomaly_events": int(n_anomaly_events),
                "n_anomalous_readings": int(n_anomalies),
                "max_anomaly_severity": max_anomaly_severity,
                "avg_anomaly_score": features.get("avg_anomaly_score"),
                "total_anomaly_duration_hours": features.get("total_anomaly_duration_hours"),
                "building_category": features.get("building_category", "unknown"),
            },
            "baseline_values": {
                "expected_anomaly_events": MIN_ANOMALY_EVENTS - 1,
                "assumption": "Occasional anomalies are expected in any building",
            },
            "measured_values": {
                "actual_anomaly_events": int(n_anomaly_events),
                "actual_anomalous_readings": int(n_anomalies),
            },
            "priority": self._calculate_priority(n_anomaly_events, severity),
            "confidence": "high" if severity == "high" and n_anomaly_events >= 5 else "medium",
        }

    def _calculate_priority(self, n_events, severity):
        if severity == "high" or n_events >= 5:
            return "high"
        elif severity == "medium" or n_events >= 3:
            return "medium"
        else:
            return "low"


# RULE E: High energy intensity
class RuleEHighEnergyIntensity(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_E",
            name="High Energy Intensity",
            description="Building has relatively high electricity consumption "
                        "per square meter compared to category norms.",
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        intensity = features.get("energy_intensity_kwh_per_sqm")
        category = features.get("building_category", "unknown")
        sqm = features.get("building_sqm")

        if np.isnan(intensity) or intensity is None or sqm is None or sqm <= 0:
            return None

        thresholds = {
            "office": ENERGY_INTENSITY_OFFICE,
            "education": ENERGY_INTENSITY_EDUCATION,
            "college/university": ENERGY_INTENSITY_EDUCATION,
            "public services": 4.0,
            "lodging/residential": 6.0,
            "parking": ENERGY_INTENSITY_PARKING,
        }

        threshold = thresholds.get(category.lower(), ENERGY_INTENSITY_OFFICE)

        if intensity > threshold:
            exceed_pct = (intensity / threshold - 1) * 100

            return {
                "opportunity_type": "high_energy_intensity",
                "rule_id": self.rule_id,
                "title": f"High Energy Intensity - {category.title()}",
                "description": (
                    f"Building has energy intensity of {intensity:.2f} kWh/sqm, "
                    f"which exceeds the {category} baseline of {threshold:.2f} kWh/sqm. "
                    f"This represents {exceed_pct:.1f}% above expected norms for "
                    f"this building category. Potential areas for improvement include "
                    f"HVAC efficiency, lighting upgrades, or equipment scheduling."
                ),
                "supporting_evidence": {
                    "energy_intensity_kwh_per_sqm": round(intensity, 2),
                    "energy_intensity_threshold_kwh_per_sqm": round(threshold, 2),
                    "exceeds_baseline_by_pct": round(exceed_pct, 1),
                    "building_area_sqm": round(sqm, 1),
                    "building_category": category,
                    "total_annual_est_kwh": round(intensity * sqm, 1),
                },
                "baseline_values": {
                    "expected_intensity_kwh_per_sqm": round(threshold, 2),
                    "building_area_sqm": round(sqm, 1),
                    "assumption": "Category-typical energy intensity",
                },
                "measured_values": {
                    "actual_intensity_kwh_per_sqm": round(intensity, 2),
                    "actual_building_area_sqm": round(sqm, 1),
                },
                "priority": self._calculate_priority(intensity, threshold),
                "confidence": "medium" if sqm > 0 else "low",
            }
        return None

    def _calculate_priority(self, intensity, threshold):
        ratio = intensity / threshold
        if ratio >= 2.0:
            return "critical"
        elif ratio >= 1.5:
            return "high"
        elif ratio >= 1.2:
            return "medium"
        else:
            return "low"


# RULE F: Forecasted demand increase
class RuleFForecastedDemandIncrease(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_F",
            name="Forecasted Demand Increase",
            description="Future consumption is expected to increase materially "
                        "relative to historical baseline.",
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        forecasted_avg = features.get("forecasted_avg_hpf")
        trend_r2 = features.get("trend_r2")
        avg_consumption = features.get("avg_consumption_kwh")
        category = features.get("building_category", "unknown")

        if np.isnan(forecasted_avg) or avg_consumption is None:
            return None

        if np.isnan(trend_r2) or trend_r2 < FORECAST_TREND_R2_THRESHOLD:
            trend_ok = False
        else:
            trend_ok = True

        if forecasted_avg > avg_consumption * FORECAST_INCREASE_MULTIPLIER:
            ratio = forecasted_avg / avg_consumption

            if ratio >= 1.5 and trend_ok:
                severity = "high"
            elif ratio >= 1.3:
                severity = "medium"
            else:
                severity = "low"

            # Build description with proper conditional text
            if trend_ok:
                trend_text = "Historical trend has moderate explanatory power (R²="
                forecast_subtext = "forecasted trend has moderate explanatory power"
                report_text = "Report "
            else:
                trend_text = "Historical trend has low explanatory power (R² is low)"
                forecast_subtext = "forecasted trend has low explanatory power"
                report_text = "Caution -"

            description = (
                f"Forecast predicts average consumption of {forecasted_avg:.1f} kWh/hour, "
                f"which is {ratio:.1f}x the historical average of {avg_consumption:.1f} kWh/hour. "
                f"{trend_text} {forecast_subtext}. "
                f"{report_text} increase may reflect growing energy demand requiring preparation."
            )

            return {
                "opportunity_type": "forecasted_demand_increase",
                "rule_id": self.rule_id,
                "title": f"Forecasted Demand Increase - {category.title()}",
                "description": description,
                "supporting_evidence": {
                    "historical_avg_kwh_per_hr": round(avg_consumption, 2),
                    "forecasted_avg_kwh_per_hr": round(forecasted_avg, 2),
                    "increase_ratio": round(ratio, 2),
                    "trend_r2": round(trend_r2, 2) if not np.isnan(trend_r2) else None,
                    "trend_signal_sufficient": trend_ok,
                    "forecast_horizon_hours": features.get("forecast_horizon_hours"),
                    "building_category": category,
                },
                "baseline_values": {
                    "historical_avg_kwh_per_hr": round(avg_consumption, 2),
                    "forecast_multiplier": round(FORECAST_INCREASE_MULTIPLIER, 2),
                    "assumption": "Comparing forecast horizon average to historical average",
                },
                "measured_values": {
                    "actual_historical_avg_kwh_per_hr": round(avg_consumption, 2),
                    "forecasted_avg_kwh_per_hr": round(forecasted_avg, 2),
                },
                "priority": self._calculate_priority(ratio, severity, trend_ok),
                "confidence": "high" if trend_ok else "medium",
            }
        return None

    def _calculate_priority(self, ratio, severity, trend_ok):
        if ratio >= 1.5 and trend_ok:
            return "high"
        elif ratio >= 1.3:
            return "medium"
        else:
            return "low"


# RULE G: Consumption variability
class RuleGConsumptionVariability(OptimizationRule):
    def __init__(self):
        super().__init__(
            rule_id="RULE_G",
            name="Consumption Variability",
            description="Building has unusually volatile consumption patterns.",
        )

    def evaluate(
        self,
        features: Dict[str, any],
        building_meta: Optional[Dict] = None
    ) -> Optional[Dict[str, any]]:
        cv = features.get("coefficient_of_variation")

        if np.isnan(cv):
            return None

        if cv < CV_THRESHOLD:
            return None

        ratio = cv / CV_THRESHOLD
        if ratio >= 2.0:
            severity = "high"
        elif ratio >= 1.5:
            severity = "medium"
        else:
            severity = "low"

        return {
            "opportunity_type": "consumption_variability",
            "rule_id": self.rule_id,
            "title": f"Consumption Variability - {features.get('building_category', 'Unknown').title()}",
            "description": (
                f"Building exhibits coefficient of variation of {cv:.2f}, "
                f"which exceeds the {CV_THRESHOLD*100:.0f}% volatility threshold. "
                f"{'indicates ' if severity != 'low' else ''}highly volatile "
                f"consumption patterns that may suggest operational inconsistencies, "
                f"faulty controls, or variable occupancy patterns. Investigation "
                f"may reveal opportunities for stabilization."
            ),
            "supporting_evidence": {
                "coefficient_of_variation": round(cv, 3),
                "volatility_threshold": round(CV_THRESHOLD, 3),
                "exceeds_threshold_by_pct": round((cv / CV_THRESHOLD - 1) * 100, 1),
                "building_category": features.get("building_category", "unknown"),
            },
            "baseline_values": {
                "volatility_threshold_cv": CV_THRESHOLD,
                "assumption": "Typical buildings have CV < 40%",
            },
            "measured_values": {
                "actual_coefficient_of_variation": round(cv, 3),
            },
            "priority": self._calculate_priority(cv, severity),
            "confidence": "medium",
        }

    def _calculate_priority(self, cv, severity):
        if severity == "high" or cv >= 0.6:
            return "high"
        elif severity == "medium" or cv >= 0.5:
            return "medium"
        else:
            return "low"


# Registry of all rules
RULE_REGISTRY = [
    RuleAPersistentHighConsumption(),
    RuleBHighOvernightConsumption(),
    RuleCPeakDemandOpportunity(),
    RuleDRepeatedAnomalies(),
    RuleEHighEnergyIntensity(),
    RuleFForecastedDemandIncrease(),
    RuleGConsumptionVariability(),
]


def evaluate_all_rules(
    features: Dict[str, any],
    building_meta: Optional[Dict] = None
) -> List[Dict[str, any]]:
    recommendations = []

    for rule in RULE_REGISTRY:
        try:
            rec = rule.evaluate(features, building_meta)
            if rec is not None:
                recommendations.append(rec)
                logger.debug(f"Rule {rule.rule_id} triggered for building "
                              f"{features.get('building_id', 'unknown')}")
        except Exception as e:
            logger.warning(f"Error evaluating rule {rule.rule_id}: {e}")
            continue

    return recommendations


def deduplicate_recommendations(
    recommendations: List[Dict[str, any]]
) -> List[Dict[str, any]]:
    if not recommendations:
        return []

    deduplicated = []
    seen_keys = set()

    for rec in recommendations:
        opp_type = rec.get("opportunity_type", "unknown")
        evidence = rec.get("supporting_evidence", {})
        key_parts = [opp_type]

        for key, value in evidence.items():
            if isinstance(value, (int, float)):
                key_parts.append(f"{key}:{round(value, 1)}")
            else:
                key_parts.append(f"{key}:{value}")

        key = "|".join(key_parts)

        if key not in seen_keys:
            seen_keys.add(key)
            deduplicated.append(rec)

    return deduplicated


def generate_recommendations_for_building(
    building_id: str,
    db_path: str = "data/processed/energysense.db",
    include_anomalies: bool = True,
    include_forecasts: bool = True,
) -> Dict[str, any]:
    features = {
        "building_id": building_id,
    }

    from src.optimization_features import generate_optimization_features
    feats = generate_optimization_features(building_id, db_path, include_anomalies, include_forecasts)
    if feats:
        features.update(feats)

    building_meta = {
        "building_id": building_id,
        "sqm": features.get("building_sqm"),
        "sqft": features.get("building_sqft"),
        "category": features.get("building_category"),
    }

    recommendations = evaluate_all_rules(features, building_meta)
    recommendations = deduplicate_recommendations(recommendations)

    for rec in recommendations:
        if "priority" not in rec:
            rec["priority"] = "medium"
        if "confidence" not in rec:
            rec["confidence"] = "medium"

    return {
        "building_id": building_id,
        "recommendations": recommendations,
        "total_features_generated": len(features),
        "num_rules_evaluated": len(RULE_REGISTRY),
        "num_rules_triggered": len(recommendations),
    }