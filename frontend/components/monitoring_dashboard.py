"""
Monitoring Dashboard Component.
Provides model metadata, health status, calibration parameters, and decision policy thresholds.
"""

from typing import Dict, Any


class MonitoringDashboardFormatter:
    """Formats system health, checkpoint provenance, and latency metrics."""

    @classmethod
    def get_system_metadata(cls, engine: Any) -> Dict[str, Any]:
        """Collects checkpoint metadata, calibration values, and engine state."""
        ckpt_name = getattr(engine, "model_path", None).name if getattr(engine, "model_path", None) else "hybrid_gat_frozen_43_bundle.pt"
        feat_count = len(getattr(engine, "feature_names", [])) or 43
        dyn_count = getattr(engine, "txn_dyn_graph_dim", 17)
        slope = getattr(engine, "platt_slope", 3.6979)
        intercept = getattr(engine, "platt_intercept", -3.9380)
        weights = getattr(engine, "weights", {
            "model_risk": 0.50,
            "transaction_risk": 0.15,
            "behavioral_risk": 0.15,
            "graph_risk": 0.15,
            "device_location_risk": 0.05
        })

        return {
            "status": "operational",
            "model_architecture": "Heterogeneous Graph Attention Network (Hybrid GAT)",
            "checkpoint_name": ckpt_name,
            "feature_set": f"Frozen Canonical {feat_count} Features (Zero Leakage)",
            "tabular_features_dim": feat_count,
            "dynamic_graph_features_dim": dyn_count,
            "graph_embedding_dim": 64,
            "classifier_fusion_dim": 64 + feat_count + dyn_count,
            "calibration": {
                "method": "Platt Scaling (Logistic Sigmoid)",
                "fitted_on": "Chronological Validation Split Logits Only",
                "a_slope": round(float(slope), 4),
                "b_intercept": round(float(intercept), 4),
                "formula": f"P(fraud) = 1 / (1 + exp(-({round(float(slope), 4)} * z + ({round(float(intercept), 4)}))))",
            },
            "risk_weights": weights,
            "decision_thresholds": {
                "ALLOW": f"Score 0 - {int(getattr(engine, 'low_max', 39.0))}",
                "MFA_REQUIRED": f"Score {int(getattr(engine, 'low_max', 39.0)) + 1} - {int(getattr(engine, 'medium_max', 69.0))}",
                "BLOCK_OR_FLAG": f"Score {int(getattr(engine, 'high_min', 70.0))} - 100",
            },
            "disclaimer": "DEMO ENVIRONMENT ONLY. Evaluates offline/simulated transactions.",
        }
