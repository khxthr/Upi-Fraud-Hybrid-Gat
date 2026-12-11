"""
Fraud Probability Module for UPI Risk Engine.
Converts calibrated GAT model fraud probabilities [0.0, 1.0] into normalized model risk scores [0.0, 100.0].
"""

from typing import Union


def convert_probability_to_risk_score(fraud_probability: Union[float, int]) -> float:
    """
    Converts a continuous fraud probability into a normalized 0-100 model risk score.

    Args:
        fraud_probability: Predicted probability of fraud from Hybrid GAT in range [0.0, 1.0].

    Returns:
        Normalized model risk score in range [0.0, 100.0].

    Raises:
        ValueError: If fraud_probability is outside valid numerical bounds.
    """
    if fraud_probability is None:
        raise ValueError("fraud_probability cannot be None")

    try:
        prob = float(fraud_probability)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Invalid fraud_probability format: {fraud_probability}") from e

    # Handle slight float precision overflow safely
    if prob < -1e-5 or prob > 1.0 + 1e-5:
        raise ValueError(f"fraud_probability must be between 0.0 and 1.0, got: {prob}")

    clamped_prob = max(0.0, min(1.0, prob))
    model_risk_score = clamped_prob * 100.0
    return round(model_risk_score, 2)
