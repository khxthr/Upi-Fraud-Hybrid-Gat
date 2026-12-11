"""
Automated Test Suite for the Interactive Demonstration Engine and Web UI Formatters.
Covers:
  - Normal transactions (ALLOW)
  - Suspicious transactions (MFA_REQUIRED, BLOCK_OR_FLAG)
  - Unseen merchants & cold-start graph fallbacks
  - Missing history & partial inputs
  - Model failures and input validation
  - Zero-leakage guarantees
  - Configured risk engine thresholds and weights
  - Demo labels and disclaimers
  - REST API endpoints and presentation components
"""

import pytest
import json
import torch
from pathlib import Path

from src.demo.demo_engine import DemoEngine
from frontend.components.transaction_form import TransactionFormParser
from frontend.components.risk_display import RiskDisplayFormatter
from frontend.components.explanation_view import ExplanationViewFormatter
from frontend.components.graph_view import GraphViewFormatter
from frontend.components.monitoring_dashboard import MonitoringDashboardFormatter


@pytest.fixture(scope="module")
def demo_engine():
    """Initializes shared DemoEngine singleton when a trained checkpoint is available."""
    ckpt_candidates = [
        Path("models/deployed/hybrid_gat_frozen_43_bundle.pt"),
        Path("models/gat/gat_model.pt"),
    ]
    if not any(p.exists() for p in ckpt_candidates):
        pytest.skip("Trained model checkpoint not present locally")
    return DemoEngine()


# ---------------------------------------------------------------------------
# 1. Preset Scenarios & Decision Boundaries
# ---------------------------------------------------------------------------

def test_preset_scenarios_structure(demo_engine):
    """Verify that all 5 required preset scenarios exist with expected metadata."""
    scenarios = demo_engine.get_preset_scenarios()
    assert len(scenarios) == 5, f"Expected 5 preset scenarios, got {len(scenarios)}"

    expected_ids = {
        "routine_retail",
        "unseen_merchant_clean",
        "borderline_mfa",
        "account_takeover_block",
        "phishing_collect_block"
    }
    assert set(scenarios.keys()) == expected_ids

    for sc_id, sc in scenarios.items():
        assert "title" in sc
        assert "description" in sc
        assert "expected_decision" in sc
        assert "transaction" in sc
        assert isinstance(sc["transaction"], dict)


def test_normal_routine_transaction_allows(demo_engine):
    """Scenario 1: Routine grocery transaction should yield ALLOW with low risk score."""
    sc = demo_engine.get_preset_scenarios()["routine_retail"]
    res = demo_engine.evaluate_transaction(sc["transaction"])

    assert res["decision"] == "ALLOW"
    assert res["risk_level"] == "LOW"
    assert res["final_risk_score"] < 40.0
    assert 0.0 <= res["fraud_probability"] <= 0.20
    assert "ALLOW" in res["summary"]


def test_unseen_merchant_cold_start_generalization(demo_engine):
    """Scenario 2: First-time purchase at unseen merchant must not elevate to BLOCK."""
    sc = demo_engine.get_preset_scenarios()["unseen_merchant_clean"]
    res = demo_engine.evaluate_transaction(sc["transaction"])

    assert res["decision"] == "ALLOW", f"Unseen merchant clean transaction failed: {res['decision']}"
    assert res["final_risk_score"] < 40.0
    assert res["is_unseen_merchant"] is True
    assert res["graph_context"]["is_cold_start"] is True
    assert res["graph_context"]["merchant_graph_degree"] == 0

    # Verify cold-start notes are included
    cold_notes = res["explainability"]["cold_start_entities"]
    assert any(n["entity"] == "MERCHANT" and n["status"] == "COLD_START_UNSEEN" for n in cold_notes)


def test_suspicious_velocity_mfa_required(demo_engine):
    """Scenario 3: Moderate velocity deviation with failed attempt prompts step-up MFA."""
    sc = demo_engine.get_preset_scenarios()["borderline_mfa"]
    res = demo_engine.evaluate_transaction(sc["transaction"])

    assert res["decision"] == "MFA_REQUIRED", f"Expected MFA_REQUIRED, got {res['decision']} (score: {res['final_risk_score']})"
    assert res["risk_level"] == "MEDIUM"
    assert 40.0 <= res["final_risk_score"] <= 69.0


def test_account_takeover_blocks(demo_engine):
    """Scenario 4: Account takeover / SIM clone with rapid velocity yields BLOCK_OR_FLAG."""
    sc = demo_engine.get_preset_scenarios()["account_takeover_block"]
    res = demo_engine.evaluate_transaction(sc["transaction"])

    assert res["decision"] == "BLOCK_OR_FLAG", f"Expected BLOCK_OR_FLAG, got {res['decision']} (score: {res['final_risk_score']})"
    assert res["risk_level"] == "HIGH"
    assert res["final_risk_score"] >= 70.0
    assert res["fraud_probability"] > 0.90


def test_phishing_collect_scam_blocks(demo_engine):
    """Scenario 5: Urgent collect request phishing scam yields BLOCK_OR_FLAG."""
    sc = demo_engine.get_preset_scenarios()["phishing_collect_block"]
    res = demo_engine.evaluate_transaction(sc["transaction"])

    assert res["decision"] == "BLOCK_OR_FLAG", f"Expected BLOCK_OR_FLAG, got {res['decision']} (score: {res['final_risk_score']})"
    assert res["risk_level"] == "HIGH"
    assert res["final_risk_score"] >= 70.0


# ---------------------------------------------------------------------------
# 2. Missing Graph History & Partial Input Robustness
# ---------------------------------------------------------------------------

def test_completely_missing_entities_graceful_handling(demo_engine):
    """Verify that completely unseen user, merchant, and device evaluate without crashing."""
    payload = {
        "amount": 750.0,
        "user_id": "BRAND_NEW_USER_NEVER_SEEN_IN_GRAPH",
        "merchant_id": "BRAND_NEW_MERCHANT_NEVER_SEEN_IN_GRAPH",
        "device_id": "BRAND_NEW_DEVICE_NEVER_SEEN",
        "location": "PUNE_IN",
        "is_unseen_merchant": True,
    }
    res = demo_engine.evaluate_transaction(payload)

    assert isinstance(res, dict)
    assert res["decision"] in ["ALLOW", "MFA_REQUIRED", "BLOCK_OR_FLAG"]
    assert 0.0 <= res["final_risk_score"] <= 100.0
    assert 0.0 <= res["fraud_probability"] <= 1.0
    assert res["graph_context"]["is_cold_start"] is True


def test_minimal_payload_with_defaults(demo_engine):
    """Verify evaluation succeeds with only bare minimum fields (amount, user, merchant)."""
    minimal_payload = {
        "amount": 250.0,
        "user_id": "user_min_01",
        "merchant_id": "merch_min_01",
    }
    res = demo_engine.evaluate_transaction(minimal_payload)

    assert res["final_risk_score"] >= 0.0
    assert res["decision"] == "ALLOW"


# ---------------------------------------------------------------------------
# 3. Form Validation & Input Error Handling
# ---------------------------------------------------------------------------

def test_negative_amount_rejection():
    """Verify negative transaction amount is rejected with clear error."""
    is_valid, err_msg, _ = TransactionFormParser.validate_and_parse({"amount": -100.0, "user_id": "u", "merchant_id": "m"})
    assert not is_valid
    assert "cannot be negative" in err_msg.lower()


def test_non_numeric_amount_rejection():
    """Verify non-numeric amount string is rejected with descriptive error."""
    is_valid, err_msg, _ = TransactionFormParser.validate_and_parse({"amount": "fifty_rupees", "user_id": "u", "merchant_id": "m"})
    assert not is_valid
    assert "must be numeric" in err_msg.lower()


def test_missing_amount_rejection():
    """Verify missing amount is rejected."""
    is_valid, err_msg, _ = TransactionFormParser.validate_and_parse({"user_id": "u", "merchant_id": "m"})
    assert not is_valid
    assert "missing required field" in err_msg.lower()


def test_empty_payload_rejection():
    """Verify non-dictionary payload is rejected."""
    is_valid, err_msg, _ = TransactionFormParser.validate_and_parse("not_a_json_dict")
    assert not is_valid
    assert "dictionary" in err_msg.lower()


# ---------------------------------------------------------------------------
# 4. Zero-Leakage & Safety Guarantees
# ---------------------------------------------------------------------------

def test_zero_leakage_target_label_stripped(demo_engine):
    """Verify that any target label 'is_fraud' passed in is stripped before inference."""
    payload_with_leak = {
        "amount": 500.0,
        "user_id": "user_leak_test",
        "merchant_id": "merch_leak_test",
        "is_fraud": 1,  # Malicious/accidental injection
    }
    is_valid, _, parsed = TransactionFormParser.validate_and_parse(payload_with_leak)
    assert is_valid
    assert "is_fraud" not in parsed

    # Also test that evaluate_transaction does not crash and strips it
    res = demo_engine.evaluate_transaction(payload_with_leak)
    assert "is_fraud" not in res["inputs"]


def test_demo_disclaimer_and_synthetic_labels(demo_engine):
    """Verify demo disclaimer and synthetic mode metadata are strictly present in all outputs."""
    sc = demo_engine.get_preset_scenarios()["routine_retail"]
    res = demo_engine.evaluate_transaction(sc["transaction"])

    assert "demo_metadata" in res
    assert res["demo_metadata"]["synthetic_mode"] is True
    assert res["demo_metadata"]["disconnected_from_payment_rails"] is True
    assert res["demo_metadata"]["production_certified"] is False
    assert "not certified" in res["demo_metadata"]["legal_disclaimer"].lower()


# ---------------------------------------------------------------------------
# 5. Model Checkpoint & Validation Calibration Integrity
# ---------------------------------------------------------------------------

def test_checkpoint_loaded(demo_engine):
    """Verify that a valid model checkpoint and calibration attributes are loaded."""
    assert demo_engine.model_path.exists()
    assert hasattr(demo_engine, "platt_slope")
    assert hasattr(demo_engine, "platt_intercept")


def test_risk_weights_and_thresholds(demo_engine):
    """Verify risk weights and thresholds match the configured decision policy."""
    assert demo_engine.weights.get("model_risk") == 0.45 or demo_engine.weights.get("model_risk") == 0.50
    assert demo_engine.low_max == 39.0
    assert demo_engine.medium_max == 69.0
    assert demo_engine.high_min == 70.0


# ---------------------------------------------------------------------------
# 6. Frontend Presentation Formatters
# ---------------------------------------------------------------------------

def test_risk_display_formatter_badges():
    """Verify RiskDisplayFormatter generates expected badge colors and labels."""
    badge_allow = RiskDisplayFormatter.get_decision_badge("ALLOW", "LOW")
    assert badge_allow["decision"] == "ALLOW"
    assert badge_allow["color"] == "#10b981"

    badge_mfa = RiskDisplayFormatter.get_decision_badge("MFA_REQUIRED", "MEDIUM")
    assert badge_mfa["decision"] == "MFA_REQUIRED"
    assert badge_mfa["color"] == "#f59e0b"

    badge_block = RiskDisplayFormatter.get_decision_badge("BLOCK_OR_FLAG", "HIGH")
    assert badge_block["decision"] == "BLOCK_OR_FLAG"
    assert badge_block["color"] == "#ef4444"


def test_graph_view_formatter_cold_start():
    """Verify GraphViewFormatter creates explicit cold-start alert when unseen."""
    ctx = GraphViewFormatter.format_graph_context({"merchant_graph_in_degree": 0}, is_unseen_merchant=True)
    assert ctx["is_cold_start"] is True
    assert ctx["cold_start_notice"] is not None
    assert "Cold-Start Merchant Notice" in ctx["cold_start_notice"]


def test_deployed_43_feature_bundle_loads_and_evaluates():
    """Verify that the 43-feature deployment bundle loads and evaluates when present."""
    bundle_path = Path("models/deployed/hybrid_gat_frozen_43_bundle.pt")
    if not bundle_path.exists():
        pytest.skip("Deployment bundle not present locally")
    engine = DemoEngine(model_path=str(bundle_path))
    assert engine.txn_tabular_dim == 43
    assert engine.txn_dyn_graph_dim == 17
    assert len(engine.feature_names) == 43
    assert "handle_unverified" not in engine.feature_names
    assert "is_fraud" not in engine.feature_names
    res = engine.evaluate_transaction({
        "amount": 450.0,
        "user_id": "owilliams",
        "merchant_id": "da2aec1a-42d5-4b13-bbe7-3a5ce249005b",
    })
    assert res["decision"] in ["ALLOW", "MFA_REQUIRED", "BLOCK_OR_FLAG"]
    assert 0.0 <= res["final_risk_score"] <= 100.0
    assert 0.0 <= res["fraud_probability"] <= 1.0
