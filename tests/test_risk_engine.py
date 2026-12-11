"""
Unit tests for the Risk Engine and Decision Layer in UPI Fraud Detection.
Covers probability conversion, rule evaluation, weighted scoring, policy decisions,
boundary handling, and deterministic explainability.
"""

import pytest
from src.risk_engine.fraud_probability import convert_probability_to_risk_score
from src.risk_engine.risk_rules import (
    evaluate_transaction_risk,
    evaluate_behavioral_risk,
    evaluate_graph_risk,
    evaluate_device_location_risk
)
from src.risk_engine.risk_score import (
    compute_final_risk_score,
    validate_weights,
    DEFAULT_WEIGHTS
)
from src.risk_engine.decision_engine import DecisionEngine, RiskEngine


def test_fraud_probability_conversion():
    """1: Verify fraud probability conversion to 0-100 scale."""
    assert convert_probability_to_risk_score(0.0) == 0.0
    assert convert_probability_to_risk_score(0.82) == 82.0
    assert convert_probability_to_risk_score(1.0) == 100.0
    assert convert_probability_to_risk_score(0.5555) == 55.55

    # Invalid probability values
    with pytest.raises(ValueError):
        convert_probability_to_risk_score(-0.5)
    with pytest.raises(ValueError):
        convert_probability_to_risk_score(1.5)
    with pytest.raises(ValueError):
        convert_probability_to_risk_score(None)


def test_component_scores_clamped_bounds():
    """2: Verify all component rule scores stay within [0, 100]."""
    # High-risk transaction triggering multiple rules
    extreme_txn = {
        "amount": 100000.0,
        "request_amount_roundness": 1.0,
        "is_collection_request": 1.0,
        "has_urgent_keywords": 1.0,
        "authentication_attempts": 5.0,
        "failed_transaction_count": 4.0,
        "transaction_velocity": 5.0,
        "time_pressure_indicators": 5.0,
        "amount_deviation_from_user_mean": 6.0,
        "amount_to_historical_mean_ratio": 10.0,
        "rapid_transaction_flag": 1.0,
        "time_since_last_transaction": 10.0,
        "is_night_transaction": 1.0,
        "pin_entry_pasted": 1.0,
        "is_new_device_for_user": 1.0,
        "is_new_location_for_user": 1.0,
        "unusual_device_flag": 1.0,
        "unusual_ip_flag": 1.0,
        "unusual_location_flag": 1.0,
        "geographic_disparity": 500.0,
        "screen_mirroring_installed": 1.0
    }
    extreme_dyn_graph = {
        "shared_device_user_count": 10.0,
        "user_recent_graph_activity_30m": 15.0,
        "device_recent_graph_activity_30m": 12.0,
        "device_graph_degree": 25.0
    }
    thresholds = {}

    t_score, _ = evaluate_transaction_risk(extreme_txn, thresholds)
    b_score, _ = evaluate_behavioral_risk(extreme_txn, thresholds)
    g_score, _ = evaluate_graph_risk(extreme_txn, extreme_dyn_graph, thresholds)
    d_score, _ = evaluate_device_location_risk(extreme_txn, thresholds)

    assert 0.0 <= t_score <= 100.0
    assert 0.0 <= b_score <= 100.0
    assert 0.0 <= g_score <= 100.0
    assert 0.0 <= d_score <= 100.0

    # Low-risk transaction (clean baseline)
    clean_txn = {"amount": 250.0, "time_since_last_transaction": 86400.0}
    clean_t, _ = evaluate_transaction_risk(clean_txn, thresholds)
    clean_b, _ = evaluate_behavioral_risk(clean_txn, thresholds)
    clean_g, _ = evaluate_graph_risk(clean_txn, {}, thresholds)
    clean_d, _ = evaluate_device_location_risk(clean_txn, thresholds)

    assert clean_t == 0.0
    assert clean_b == 0.0
    assert clean_g == 0.0
    assert clean_d == 0.0


def test_final_score_clamped_and_weights_validation():
    """3, 4, 5: Verify final score calculation and weight validation."""
    # Valid weights
    score = compute_final_risk_score(
        model_risk=80.0,
        transaction_risk=70.0,
        behavioral_risk=60.0,
        graph_risk=50.0,
        device_location_risk=40.0
    )
    # Expected: 0.50*80 + 0.15*70 + 0.15*60 + 0.15*50 + 0.05*40 = 40 + 10.5 + 9 + 7.5 + 2 = 69.0
    assert pytest.approx(score, 0.01) == 69.0
    assert 0.0 <= score <= 100.0

    # Invalid weights sum != 1.0
    with pytest.raises(ValueError, match="must sum to exactly 1.0"):
        compute_final_risk_score(
            model_risk=50.0, transaction_risk=50.0, behavioral_risk=50.0,
            graph_risk=50.0, device_location_risk=50.0,
            weights={"model_risk": 0.5, "transaction_risk": 0.2, "behavioral_risk": 0.2, "graph_risk": 0.2, "device_location_risk": 0.2}
        )

    # Missing weight key
    with pytest.raises(ValueError, match="Missing required risk weights"):
        validate_weights({"model_risk": 0.5, "transaction_risk": 0.5})

    # Negative weight
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_weights({
            "model_risk": 1.2, "transaction_risk": -0.2, "behavioral_risk": 0.0,
            "graph_risk": 0.0, "device_location_risk": 0.0
        })


def test_decision_engine_tiers_and_boundaries():
    """6, 7, 8, 9: Verify decision policies and boundary conditions."""
    engine = DecisionEngine(low_max=39.0, medium_max=69.0)

    # LOW -> ALLOW
    assert engine.decide(0.0) == ("LOW", "ALLOW")
    assert engine.decide(25.0) == ("LOW", "ALLOW")
    assert engine.decide(39.0) == ("LOW", "ALLOW")

    # MEDIUM -> MFA_REQUIRED
    assert engine.decide(39.01) == ("MEDIUM", "MFA_REQUIRED")
    assert engine.decide(50.0) == ("MEDIUM", "MFA_REQUIRED")
    assert engine.decide(69.0) == ("MEDIUM", "MFA_REQUIRED")

    # HIGH -> BLOCK_OR_FLAG
    assert engine.decide(69.01) == ("HIGH", "BLOCK_OR_FLAG")
    assert engine.decide(85.0) == ("HIGH", "BLOCK_OR_FLAG")
    assert engine.decide(100.0) == ("HIGH", "BLOCK_OR_FLAG")

    # Invalid threshold initialization
    with pytest.raises(ValueError):
        DecisionEngine(low_max=70.0, medium_max=50.0)


def test_rule_traceability_and_structure():
    """10: Verify triggered rules contain complete, structured metadata."""
    txn = {
        "amount": 75000.0,
        "is_collection_request": 1.0,
        "rapid_transaction_flag": 1.0,
        "time_since_last_transaction": 15.0
    }
    _, rules_t = evaluate_transaction_risk(txn, {})
    _, rules_b = evaluate_behavioral_risk(txn, {})

    assert len(rules_t) >= 2
    assert len(rules_b) >= 1

    r0 = rules_t[0]
    assert "rule_id" in r0
    assert "category" in r0
    assert "description" in r0
    assert "observed_value" in r0
    assert "threshold" in r0
    assert "points_added" in r0


def test_independence_from_target_and_leaky_features():
    """11, 12: Verify is_fraud and handle_unverified are never required or used."""
    txn = {
        "transaction_id": "TEST_TXN_001",
        "user_id": "User_99",
        "merchant_id": "Merchant_99",
        "device_id": "Device_99",
        "location": "Loc_99",
        "amount": 1500.0,
        "is_fraud": 1,  # Should be completely ignored
        "handle_unverified": 1  # Should be completely ignored by rules
    }
    engine = RiskEngine()
    result = engine.evaluate_transaction(txn, fraud_probability=0.20)

    # Ensure rule evaluation proceeds cleanly without referencing is_fraud
    assert result["transaction_id"] == "TEST_TXN_001"
    assert result["fraud_probability"] == 0.20
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]

    # Verify no rule ID references handle_unverified
    rule_ids = [r["rule_id"] for r in result["triggered_rules"]]
    assert not any("UNVERIFIED" in rid for rid in rule_ids)


def test_deterministic_output_and_breakdown():
    """13, 14: Verify identical inputs produce identical, complete risk breakdowns."""
    txn = {
        "transaction_id": "DET_TXN_123",
        "amount": 35000.0,
        "amount_deviation_from_user_mean": 2.5,
        "is_new_device_for_user": 1.0
    }
    dyn_graph = {"shared_device_user_count": 4.0}

    engine = RiskEngine()
    res1 = engine.evaluate_transaction(txn, fraud_probability=0.65, dynamic_graph_features=dyn_graph)
    res2 = engine.evaluate_transaction(txn, fraud_probability=0.65, dynamic_graph_features=dyn_graph)

    assert res1 == res2
    assert "fraud_probability" in res1
    assert "component_scores" in res1
    assert "final_risk_score" in res1
    assert "risk_level" in res1
    assert "decision" in res1
    assert "triggered_rules" in res1
    assert set(res1["component_scores"].keys()) == {
        "model_risk", "transaction_risk", "behavioral_risk", "graph_risk", "device_location_risk"
    }
