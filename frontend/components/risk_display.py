"""
Risk Display Component.
Formats risk scores, confidence intervals, risk bands, and decision badges for display.
"""

from typing import Dict, Any, Tuple


class RiskDisplayFormatter:
    """Formats engine risk outputs into display-ready structures with color codes and labels."""

    # Decision bands defined in src/risk_engine/decision_engine.py
    DECISION_BANDS = {
        "LOW": {"min": 0, "max": 39, "decision": "ALLOW", "color": "#10b981", "bg": "rgba(16, 185, 129, 0.12)"},
        "MEDIUM": {"min": 40, "max": 69, "decision": "MFA_REQUIRED", "color": "#f59e0b", "bg": "rgba(245, 158, 11, 0.12)"},
        "HIGH": {"min": 70, "max": 100, "decision": "BLOCK_OR_FLAG", "color": "#ef4444", "bg": "rgba(239, 68, 68, 0.12)"},
    }

    @classmethod
    def get_decision_badge(cls, decision: str, risk_level: str) -> Dict[str, str]:
        """Returns styling attributes and readable text for the operational decision."""
        band = cls.DECISION_BANDS.get(risk_level, cls.DECISION_BANDS["LOW"])
        label_map = {
            "ALLOW": "ALLOW (Low Risk)",
            "MFA_REQUIRED": "MFA REQUIRED (Moderate Risk)",
            "BLOCK_OR_FLAG": "BLOCK OR FLAG (High Risk)",
        }
        return {
            "decision": decision,
            "risk_level": risk_level,
            "label": label_map.get(decision, decision),
            "color": band["color"],
            "background": band["bg"],
        }

    @classmethod
    def format_component_breakdown(cls, component_scores: Dict[str, float]) -> Dict[str, Dict[str, Any]]:
        """
        Formats component risk scores (0-100) and configured weights for visualization.
        Synchronized with backend RiskEngine DEFAULT_WEIGHTS (50/15/15/15/5).
        """
        weights = {
            "model_risk": 0.50,
            "transaction_risk": 0.15,
            "behavioral_risk": 0.15,
            "graph_risk": 0.15,
            "device_location_risk": 0.05,
        }
        display_names = {
            "model_risk": "Deep GAT Model",
            "transaction_risk": "Transaction Profile",
            "behavioral_risk": "Behavioral Profile",
            "graph_risk": "Graph Topology",
            "device_location_risk": "Device & Location",
        }

        breakdown = {}
        for key, weight in weights.items():
            # Resolve canonical key with fallback alias for device_risk
            val = component_scores.get(key)
            if val is None and key == "device_location_risk":
                val = component_scores.get("device_risk", 0.0)
            score = float(val if val is not None else 0.0)
            score_clamped = max(0.0, min(100.0, score))
            breakdown[key] = {
                "name": display_names.get(key, key),
                "score": round(score_clamped, 2),
                "weight": weight,
                "weight_pct": f"{int(weight * 100)}%",
                "contribution": round(score_clamped * weight, 2),
            }
        return breakdown
