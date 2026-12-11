"""
Risk Score Calculation Module for UPI Fraud Detection Engine.
Calculates the weighted final risk score from the 5 normalized risk dimensions:
  1. Model Risk (GAT)
  2. Transaction Risk
  3. Temporal/Behavioral Risk
  4. Graph Structural Risk
  5. Device/Location Risk
"""

from typing import Dict, Optional

# Default engineering weights
DEFAULT_WEIGHTS: Dict[str, float] = {
    "model_risk": 0.50,
    "transaction_risk": 0.15,
    "behavioral_risk": 0.15,
    "graph_risk": 0.15,
    "device_location_risk": 0.05
}


def validate_weights(weights: Dict[str, float]) -> None:
    """
    Validates that all required weight keys exist and sum to 1.0.

    Args:
        weights: Dictionary of risk dimension weights.

    Raises:
        ValueError: If weights are missing, negative, or do not sum to 1.0.
    """
    required_keys = {"model_risk", "transaction_risk", "behavioral_risk", "graph_risk", "device_location_risk"}
    missing = required_keys - set(weights.keys())
    if missing:
        raise ValueError(f"Missing required risk weights: {missing}")

    for k, v in weights.items():
        if v < 0.0:
            raise ValueError(f"Risk weight for '{k}' cannot be negative, got: {v}")

    weight_sum = sum(weights[k] for k in required_keys)
    if abs(weight_sum - 1.0) > 1e-4:
        raise ValueError(f"Risk component weights must sum to exactly 1.0, got: {weight_sum:.6f}")


def compute_final_risk_score(
    model_risk: float,
    transaction_risk: float,
    behavioral_risk: float,
    graph_risk: float,
    device_location_risk: float,
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Computes the composite final risk score [0.0, 100.0] via weighted linear combination.

    Args:
        model_risk: Normalized model fraud risk score [0.0, 100.0].
        transaction_risk: Observable transaction-level risk score [0.0, 100.0].
        behavioral_risk: Temporal/behavioral baseline deviation score [0.0, 100.0].
        graph_risk: Dynamic graph structural connectivity risk score [0.0, 100.0].
        device_location_risk: Device integrity and geolocation disparity risk score [0.0, 100.0].
        weights: Optional dictionary of component weights summing to 1.0.

    Returns:
        Final risk score in range [0.0, 100.0].
    """
    active_weights = weights if weights is not None else DEFAULT_WEIGHTS
    validate_weights(active_weights)

    # Validate and clamp component inputs
    m_clamped = max(0.0, min(100.0, float(model_risk)))
    t_clamped = max(0.0, min(100.0, float(transaction_risk)))
    b_clamped = max(0.0, min(100.0, float(behavioral_risk)))
    g_clamped = max(0.0, min(100.0, float(graph_risk)))
    d_clamped = max(0.0, min(100.0, float(device_location_risk)))

    final_score = (
        active_weights["model_risk"] * m_clamped +
        active_weights["transaction_risk"] * t_clamped +
        active_weights["behavioral_risk"] * b_clamped +
        active_weights["graph_risk"] * g_clamped +
        active_weights["device_location_risk"] * d_clamped
    )

    return round(max(0.0, min(100.0, final_score)), 2)
