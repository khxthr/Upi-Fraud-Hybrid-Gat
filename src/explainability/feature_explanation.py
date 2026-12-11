"""
Feature-Based Explanation Module for UPI Fraud Detection.
Extracts, formats, and ranks explainability factors from observable transaction,
behavioral, device, and location telemetry without using target labels or leaky surrogates.
"""

from typing import Dict, Any, List, Optional


class FeatureFactor:
    """Represents a single structured explanatory factor for a transaction decision."""
    def __init__(
        self,
        rule_id: str,
        category: str,
        factor: str,
        description: str,
        observed_value: Any,
        threshold: Any,
        contribution: float,
        severity: str = "MEDIUM"
    ):
        self.rule_id = rule_id
        self.category = category.lower()
        self.factor = factor
        self.description = description
        self.observed_value = observed_value
        self.threshold = threshold
        self.contribution = round(float(contribution), 2)
        self.severity = severity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "factor": self.factor,
            "description": self.description,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
            "contribution": self.contribution,
            "severity": self.severity
        }


class FeatureExplainer:
    """
    Parses Risk Engine triggered rules and observable feature telemetry to produce
    prioritized, human-interpretable feature-level risk factors.
    """
    def __init__(self):
        # Human-friendly short titles for standard rule IDs
        self.rule_titles: Dict[str, str] = {
            "RULE_TXN_AMOUNT_CRITICAL": "Critical Transaction Amount",
            "RULE_TXN_AMOUNT_ELEVATED": "Elevated Transaction Amount",
            "RULE_TXN_AMOUNT_ROUNDNESS": "Suspicious Round Payment Amount",
            "RULE_TXN_COLLECT_REQUEST": "Inbound UPI Collect / Pull Request",
            "RULE_TXN_URGENT_KEYWORDS": "Social Engineering / Urgency Keywords",
            "RULE_TXN_LOW_ACCEPTANCE_RATE": "Low Requester Historical Acceptance Rate",
            "RULE_TXN_MULTIPLE_AUTH_ATTEMPTS": "Multiple Authentication Attempts",
            "RULE_TXN_RECENT_FAILURES": "Recent Failed Payment Attempts",
            "RULE_TXN_HIGH_VELOCITY": "Elevated Instantaneous Payment Velocity",
            "RULE_TXN_TIME_PRESSURE": "Payment Time Pressure Indicators",
            "RULE_BEH_AMOUNT_ZSCORE_CRITICAL": "Critical Amount Deviation from User Baseline",
            "RULE_BEH_AMOUNT_ZSCORE_ELEVATED": "Elevated Amount Deviation from User Baseline",
            "RULE_BEH_AMOUNT_HISTORICAL_SPIKE": "Significant Amount Spike vs Historical Average",
            "RULE_BEH_RAPID_TXN_BURST": "Rapid Successive Transaction Burst",
            "RULE_BEH_NIGHT_TRANSACTION": "Unusual Overnight Transaction Timing",
            "RULE_BEH_INPUT_TIMING_ANOMALY": "Biometric Typing Rhythm Inconsistency",
            "RULE_BEH_INPUT_PAUSE_ANOMALY": "Abnormal Inter-Keystroke Hesitation",
            "RULE_BEH_PIN_ENTRY_PASTED": "Clipboard Pasted UPI PIN Entry",
            "RULE_BEH_APP_SWITCHING_BURST": "Frequent App-Switching During Payment",
            "RULE_BEH_RAPID_LINK_TO_PAYMENT": "Instantaneous Checkout After External Link",
            "RULE_GRAPH_DEVICE_FARMING_CRITICAL": "Critical Multi-User Device Sharing (Farming)",
            "RULE_GRAPH_DEVICE_FARMING_ELEVATED": "Multi-User Device Hardware Sharing",
            "RULE_GRAPH_USER_BURST_ACTIVITY": "High User 30-Minute Graph Activity Burst",
            "RULE_GRAPH_DEVICE_BURST_ACTIVITY": "High Device 30-Minute Graph Activity Burst",
            "RULE_GRAPH_MERCHANT_BURST_ACTIVITY": "High Merchant Inbound Transaction Burst",
            "RULE_GRAPH_FIRST_USER_MERCHANT_LINK": "First-Time High-Value User-Merchant Link",
            "RULE_GRAPH_HIGH_DEGREE_DEVICE": "High Degree Device Node",
            "RULE_DEV_NEW_DEVICE_FOR_USER": "Unseen Device Hardware for User",
            "RULE_DEV_NEW_LOCATION_FOR_USER": "Unseen Geolocation for User",
            "RULE_DEV_UNUSUAL_DEVICE_FLAG": "Hardware Spoofing / Rooted Device Telemetry",
            "RULE_DEV_UNUSUAL_IP_FLAG": "High-Risk IP Subnet (VPN/Proxy/TOR)",
            "RULE_DEV_UNUSUAL_LOCATION_FLAG": "Impossible Geolocation Travel Velocity",
            "RULE_DEV_GEO_DISPARITY_CRITICAL": "Critical Physical Geolocation Disparity",
            "RULE_DEV_GEO_DISPARITY_ELEVATED": "Elevated Physical Geolocation Disparity",
            "RULE_DEV_IP_GEO_DISPARITY": "Discrepancy Between IP Subnet and GPS Location",
            "RULE_DEV_OTP_INCONSISTENCY": "OTP Recipient Device Mismatch",
            "RULE_DEV_SCREEN_MIRRORING_DETECTED": "Active Screen Mirroring / Remote Access"
        }

    def _determine_severity(self, points: float) -> str:
        """Categorizes numerical contribution into severity tiers."""
        if points >= 25.0:
            return "HIGH"
        elif points >= 15.0:
            return "MEDIUM"
        return "LOW"

    def extract_factors_from_rules(
        self,
        triggered_rules: List[Dict[str, Any]]
    ) -> List[FeatureFactor]:
        """
        Converts raw Risk Engine triggered rule metadata into structured explanation factors.

        Args:
            triggered_rules: List of rule dicts from Risk Engine evaluation.

        Returns:
            List of FeatureFactor instances.
        """
        factors: List[FeatureFactor] = []
        for r in triggered_rules:
            rule_id = r.get("rule_id", "UNKNOWN_RULE")
            cat = r.get("category", "GENERAL").lower()
            desc = r.get("description", "")
            obs = r.get("observed_value", None)
            thresh = r.get("threshold", None)
            pts = float(r.get("points_added", 0.0))

            title = self.rule_titles.get(rule_id, rule_id.replace("RULE_", "").replace("_", " ").title())
            severity = self._determine_severity(pts)

            factors.append(FeatureFactor(
                rule_id=rule_id,
                category=cat,
                factor=title,
                description=desc,
                observed_value=obs,
                threshold=thresh,
                contribution=pts,
                severity=severity
            ))

        return factors

    def get_top_factors(
        self,
        factors: List[FeatureFactor],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Ranks explanatory factors in descending order of contribution and returns top_k dicts.

        Args:
            factors: List of FeatureFactor objects.
            top_k: Maximum number of top factors to return.

        Returns:
            List of top factor dictionaries.
        """
        # Sort primarily by contribution points descending, secondarily by rule_id for determinism
        sorted_factors = sorted(
            factors,
            key=lambda x: (x.contribution, x.rule_id),
            reverse=True
        )
        return [f.to_dict() for f in sorted_factors[:top_k]]

    def compute_local_sensitivity(
        self,
        transaction: Dict[str, Any],
        triggered_rules: List[Dict[str, Any]],
        final_risk_score: float
    ) -> List[Dict[str, Any]]:
        """
        Computes local sensitivity impact by calculating the percentage contribution of
        each triggered factor to the total accumulated rule points.

        Args:
            transaction: Observable transaction dictionary.
            triggered_rules: List of triggered rules.
            final_risk_score: Current final risk score [0, 100].

        Returns:
            List of sensitivity impact dictionaries sorted by relative impact.
        """
        total_rule_points = sum(float(r.get("points_added", 0.0)) for r in triggered_rules)
        sensitivity_reports = []

        for r in triggered_rules:
            pts = float(r.get("points_added", 0.0))
            rel_impact = (pts / total_rule_points * 100.0) if total_rule_points > 0 else 0.0
            rule_id = r.get("rule_id", "UNKNOWN")
            title = self.rule_titles.get(rule_id, rule_id)

            sensitivity_reports.append({
                "factor": title,
                "rule_id": rule_id,
                "absolute_points": round(pts, 2),
                "relative_rule_share_pct": round(rel_impact, 2)
            })

        sensitivity_reports.sort(key=lambda x: x["absolute_points"], reverse=True)
        return sensitivity_reports
