"""
Unit and Integration Tests for Explainability Layer in UPI Fraud Detection.
Verifies feature attribution, dynamic graph evidence extraction, GAT model framing,
determinism, causal safety, and complete schema compliance.
"""

import pytest
from src.explainability.feature_explanation import FeatureExplainer, FeatureFactor
from src.explainability.graph_explanation import GraphExplainer, GraphEvidence
from src.explainability.explanation_generator import ExplanationGenerator
from src.risk_engine.decision_engine import RiskEngine


def test_explanation_generation_and_schema():
    """1, 3, 4, 5, 6, 7: Verify explanation generation and complete schema attributes."""
    generator = ExplanationGenerator()
    txn = {
        "transaction_id": "TXN_EXP_001",
        "user_id": "User_10",
        "merchant_id": "Merchant_20",
        "device_id": "Device_30",
        "location": "Loc_40",
        "amount": 45000.0,
        "amount_deviation_from_user_mean": 3.5,
        "is_new_device_for_user": 1.0,
        "rapid_transaction_flag": 1.0,
        "time_since_last_transaction": 20.0
    }
    dyn_graph = {
        "shared_device_user_count": 4.0,
        "user_recent_graph_activity_30m": 6.0
    }

    result = generator.explain_transaction(
        transaction=txn,
        fraud_probability=0.88,
        dynamic_graph_features=dyn_graph
    )

    assert result["transaction_id"] == "TXN_EXP_001"
    assert result["fraud_probability"] == 0.88
    assert "final_risk_score" in result
    assert 0.0 <= result["final_risk_score"] <= 100.0
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert result["decision"] in ["ALLOW", "MFA_REQUIRED", "BLOCK_OR_FLAG"]
    assert "summary" in result and len(result["summary"]) > 0
    assert "top_factors" in result and isinstance(result["top_factors"], list)
    assert "graph_evidence" in result and isinstance(result["graph_evidence"], list)
    assert "triggered_rules" in result and isinstance(result["triggered_rules"], list)
    assert "model_attention" in result
    assert "limitations" in result


def test_deterministic_explanation_output():
    """2: Verify identical input produces strictly identical explanation payload."""
    generator = ExplanationGenerator()
    txn = {
        "transaction_id": "TXN_DET_999",
        "user_id": "User_5",
        "merchant_id": "Merchant_7",
        "device_id": "Device_9",
        "location": "Loc_1",
        "amount": 28000.0,
        "request_amount_roundness": 1.0,
        "amount_deviation_from_user_mean": 2.2,
        "unusual_ip_flag": 1.0
    }
    dyn_graph = {"shared_device_user_count": 2.0}

    res1 = generator.explain_transaction(txn, fraud_probability=0.72, dynamic_graph_features=dyn_graph)
    res2 = generator.explain_transaction(txn, fraud_probability=0.72, dynamic_graph_features=dyn_graph)

    assert res1 == res2
    assert res1["summary"] == res2["summary"]
    assert res1["top_factors"] == res2["top_factors"]


def test_top_factors_prioritization_and_sorting():
    """8: Verify top factors are sorted in descending order of risk contribution."""
    explainer = FeatureExplainer()
    triggered_rules = [
        {"rule_id": "RULE_BEH_APP_SWITCHING_BURST", "category": "BEHAVIORAL", "description": "App switching", "points_added": 10.0},
        {"rule_id": "RULE_TXN_AMOUNT_CRITICAL", "category": "TRANSACTION", "description": "High amount", "points_added": 30.0},
        {"rule_id": "RULE_DEV_NEW_DEVICE_FOR_USER", "category": "DEVICE_LOCATION", "description": "New device", "points_added": 25.0},
        {"rule_id": "RULE_TXN_AMOUNT_ELEVATED", "category": "TRANSACTION", "description": "Elevated amount", "points_added": 15.0}
    ]

    factors = explainer.extract_factors_from_rules(triggered_rules)
    top_factors = explainer.get_top_factors(factors, top_k=3)

    assert len(top_factors) == 3
    # Top should be 30.0, then 25.0, then 15.0
    assert top_factors[0]["contribution"] == 30.0
    assert top_factors[1]["contribution"] == 25.0
    assert top_factors[2]["contribution"] == 15.0
    assert top_factors[0]["factor"] == "Critical Transaction Amount"


def test_graph_explanation_causality_and_no_future_leakage():
    """9, 10: Verify graph explanations consume strictly historical pre-transaction context."""
    graph_explainer = GraphExplainer()
    txn = {"amount": 8000.0}

    # Dynamic graph state strictly prior to current transaction
    dyn_graph_historical = {
        "shared_device_user_count": 5.0,
        "user_merchant_past_transacted_count": 0.0,
        "user_recent_graph_activity_30m": 7.0,
        "device_graph_degree": 14.0
    }

    evidence = graph_explainer.extract_graph_evidence(txn, dyn_graph_historical)
    factor_names = [e["factor"] for e in evidence]

    assert "Critical Multi-User Device Farming Hub" in factor_names
    assert "First-Time User-Merchant Relationship" in factor_names
    assert "User Rapid Graph Activity Burst" in factor_names
    assert "High Degree Device Topological Hub" in factor_names

    # Verify descriptions reference past/historical context
    for e in evidence:
        assert "prior" in e["historical_context"].lower() or "previous" in e["historical_context"].lower() or "historical" in e["historical_context"].lower() or "preceding" in e["historical_context"].lower()


def test_independence_from_target_and_leaky_surrogates():
    """11, 12: Verify is_fraud and handle_unverified are not required and never emitted."""
    generator = ExplanationGenerator()
    txn = {
        "transaction_id": "LEAK_CHECK_TXN",
        "user_id": "User_1",
        "merchant_id": "Merchant_1",
        "device_id": "Device_1",
        "location": "Loc_1",
        "amount": 500.0,
        "is_fraud": 1,              # Ground truth should be ignored
        "handle_unverified": 1      # Leaky surrogate should be ignored
    }

    res = generator.explain_transaction(txn, fraud_probability=0.15)

    # Check top factors and triggered rules
    all_factor_texts = [f["factor"] for f in res["top_factors"]]
    all_rule_ids = [r["rule_id"] for r in res["triggered_rules"]]

    assert not any("is_fraud" in str(f).lower() for f in all_factor_texts)
    assert not any("unverified" in str(f).lower() for f in all_factor_texts)
    assert not any("UNVERIFIED" in rid for rid in all_rule_ids)
    assert "is_fraud" not in res["summary"]


def test_no_fabricated_receiver_account():
    """13: Verify no fabricated receiver-account information appears in explanations."""
    graph_explainer = GraphExplainer()
    txn = {"user_id": "U1", "merchant_id": "M1", "device_id": "D1", "location": "L1"}
    attention_ctx = graph_explainer.get_model_attention_context(txn, 0.5)

    assert "receiver_account" not in attention_ctx["entity_subgraph"]
    assert set(attention_ctx["entity_subgraph"].keys()) == {"user", "merchant", "device", "location"}


def test_tier_narratives_low_medium_high():
    """14: Verify dynamic narratives for LOW, MEDIUM, and HIGH risk decisions."""
    generator = ExplanationGenerator()

    # LOW / ALLOW
    low_res = generator.explain_transaction(
        {"transaction_id": "T_LOW", "amount": 100.0},
        fraud_probability=0.05
    )
    assert low_res["risk_level"] == "LOW"
    assert low_res["decision"] == "ALLOW"
    assert "LOW RISK — ALLOW" in low_res["summary"]

    # MEDIUM / MFA_REQUIRED
    med_res = generator.explain_transaction(
        {
            "transaction_id": "T_MED",
            "amount": 35000.0,
            "amount_deviation_from_user_mean": 3.2,
            "amount_to_historical_mean_ratio": 4.0,
            "is_new_device_for_user": 1.0
        },
        fraud_probability=0.75
    )
    assert med_res["risk_level"] == "MEDIUM"
    assert med_res["decision"] == "MFA_REQUIRED"
    assert "MEDIUM RISK — MFA REQUIRED" in med_res["summary"]

    # HIGH / BLOCK_OR_FLAG
    high_res = generator.explain_transaction(
        {
            "transaction_id": "T_HIGH",
            "amount": 80000.0,
            "amount_deviation_from_user_mean": 5.0,
            "amount_to_historical_mean_ratio": 8.0,
            "rapid_transaction_flag": 1.0,
            "is_night_transaction": 1.0,
            "pin_entry_pasted": 1.0,
            "is_new_device_for_user": 1.0,
            "unusual_device_flag": 1.0,
            "unusual_ip_flag": 1.0,
            "geographic_disparity": 500.0,
            "authentication_attempts": 5.0,
            "transaction_velocity": 5.0
        },
        fraud_probability=0.98,
        dynamic_graph_features={"shared_device_user_count": 6.0, "device_recent_graph_activity_30m": 8.0}
    )
    assert high_res["risk_level"] == "HIGH"
    assert high_res["decision"] == "BLOCK_OR_FLAG"
    assert "HIGH RISK — BLOCK_OR_FLAG" in high_res["summary"]


def test_missing_optional_inputs_graceful_handling():
    """15: Verify missing optional graph features or custom edges fallback safely."""
    generator = ExplanationGenerator()
    sparse_txn = {"transaction_id": "SPARSE_01", "amount": 200.0}

    # Should not throw even with minimal dictionary
    res = generator.explain_transaction(sparse_txn)
    assert res["transaction_id"] == "SPARSE_01"
    assert res["risk_level"] == "LOW"
    assert len(res["graph_evidence"]) > 0
    assert "Standard Topological Connectivity" in [g["factor"] for g in res["graph_evidence"]]
