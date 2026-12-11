"""
Unit and Integration Tests for the Terminal Demo Testing Interface (src/demo/run_detection.py).
Tests end-to-end execution, schema compliance, zero-leakage constraints, error handling,
and latency benchmarking.
"""

import os
import random
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from src.demo.run_detection import UPIDetectionDemo


@pytest.fixture(scope="module")
def demo_instance():
    """Initializes a shared UPIDetectionDemo instance for read-only tests."""
    required = [
        Path("data/processed/transactions_clean.csv"),
        Path("data/processed/transaction_features.csv"),
        Path("data/processed/labels.csv"),
        Path("data/graph/graph_data.pt"),
        Path("models/gat/gat_model.pt"),
    ]
    if not all(p.exists() for p in required):
        pytest.skip("Required local datasets and trained GAT checkpoint are not present")
    return UPIDetectionDemo()


def test_random_transaction_detection_works(demo_instance):
    """1: Verify that random transaction detection executes and returns valid schema."""
    assert len(demo_instance.all_transaction_ids) > 0
    rand_id = random.choice(demo_instance.all_transaction_ids)
    
    res = demo_instance.run_detection(rand_id, display=False)
    
    assert isinstance(res, dict)
    assert res["transaction_id"] == rand_id
    assert "fraud_probability" in res
    assert "final_risk_score" in res
    assert "risk_level" in res
    assert "decision" in res
    assert "detection_latency_ms" in res


def test_valid_transaction_id_detection(demo_instance):
    """2: Verify detection on a specific known valid transaction ID."""
    known_id = demo_instance.all_transaction_ids[0]
    res = demo_instance.run_detection(known_id, display=False)
    
    assert res["transaction_id"] == known_id
    assert 0.0 <= res["fraud_probability"] <= 1.0
    assert 0.0 <= res["final_risk_score"] <= 100.0


def test_invalid_transaction_id_handling(demo_instance):
    """3: Verify that an invalid or non-existent transaction ID raises KeyError."""
    invalid_id = "NON_EXISTENT_TXN_UUID_99999"
    with pytest.raises(KeyError) as exc_info:
        demo_instance.run_detection(invalid_id, display=False)
    
    assert "not found" in str(exc_info.value).lower()


def test_fraud_probability_range(demo_instance):
    """4: Verify that predicted fraud probability is strictly bounded in [0.0, 1.0]."""
    for _ in range(5):
        sample_id = random.choice(demo_instance.all_transaction_ids)
        res = demo_instance.run_detection(sample_id, display=False)
        prob = res["fraud_probability"]
        assert isinstance(prob, (float, int))
        assert 0.0 <= prob <= 1.0, f"Fraud probability {prob} out of bounds for {sample_id}"


def test_risk_score_range(demo_instance):
    """5: Verify that computed risk score is strictly bounded in [0.0, 100.0]."""
    for _ in range(5):
        sample_id = random.choice(demo_instance.all_transaction_ids)
        res = demo_instance.run_detection(sample_id, display=False)
        score = res["final_risk_score"]
        assert isinstance(score, (float, int))
        assert 0.0 <= score <= 100.0, f"Risk score {score} out of bounds for {sample_id}"


def test_risk_level_values(demo_instance):
    """6: Verify that risk level is strictly one of 'LOW', 'MEDIUM', or 'HIGH'."""
    valid_levels = {"LOW", "MEDIUM", "HIGH"}
    for _ in range(5):
        sample_id = random.choice(demo_instance.all_transaction_ids)
        res = demo_instance.run_detection(sample_id, display=False)
        assert res["risk_level"] in valid_levels


def test_decision_values(demo_instance):
    """7: Verify that operational decision is strictly one of ALLOW, MFA_REQUIRED, or BLOCK_OR_FLAG."""
    valid_decisions = {"ALLOW", "MFA_REQUIRED", "BLOCK_OR_FLAG"}
    for _ in range(5):
        sample_id = random.choice(demo_instance.all_transaction_ids)
        res = demo_instance.run_detection(sample_id, display=False)
        assert res["decision"] in valid_decisions


def test_explainability_output_generation(demo_instance):
    """8: Verify that explainability factors, graph evidence, triggered rules, and summary exist."""
    sample_id = demo_instance.all_transaction_ids[0]
    res = demo_instance.run_detection(sample_id, display=False)
    
    assert "top_factors" in res
    assert isinstance(res["top_factors"], list)
    assert "summary" in res
    assert isinstance(res["summary"], str) and len(res["summary"]) > 0
    assert "graph_evidence" in res
    assert isinstance(res["graph_evidence"], list)
    assert "triggered_rules" in res
    assert isinstance(res["triggered_rules"], list)
    assert "component_scores" in res
    assert isinstance(res["component_scores"], dict)


def test_ground_truth_not_passed_to_model(demo_instance):
    """9: Verify zero-leakage guarantee: 'is_fraud' is stripped before model/risk engine evaluation."""
    sample_id = demo_instance.all_transaction_ids[0]
    
    # Spy on ExplanationGenerator.explain_transaction to ensure 'is_fraud' is never in passed transaction
    with patch.object(
        demo_instance.generator,
        "explain_transaction",
        wraps=demo_instance.generator.explain_transaction
    ) as spy_explain:
        res = demo_instance.run_detection(sample_id, display=False)
        spy_explain.assert_called_once()
        call_kwargs = spy_explain.call_args.kwargs
        passed_txn = call_kwargs.get("transaction")
        passed_dyn = call_kwargs.get("dynamic_graph_features")
        
        assert "is_fraud" not in passed_txn, "CRITICAL: 'is_fraud' was leaked into model transaction input!"
        if passed_dyn:
            assert "is_fraud" not in passed_dyn, "CRITICAL: 'is_fraud' was leaked into dynamic graph input!"
        
        # Ground truth should be added strictly to output report after inference
        assert "ground_truth_label" in res
        assert res["ground_truth_label"] in (0, 1, None)


def test_detection_latency_measured(demo_instance):
    """10: Verify that detection latency is accurately measured in milliseconds (> 0)."""
    sample_id = demo_instance.all_transaction_ids[0]
    res = demo_instance.run_detection(sample_id, display=False)
    
    latency = res["detection_latency_ms"]
    assert isinstance(latency, float)
    assert latency > 0.0, f"Expected positive latency, got {latency}"


def test_missing_file_validation():
    """Verify that UPIDetectionDemo raises FileNotFoundError if a required dataset file is missing."""
    with pytest.raises(FileNotFoundError) as exc_info:
        UPIDetectionDemo(clean_path="data/processed/non_existent_file.csv")
    
    assert "missing" in str(exc_info.value).lower()
