"""
Decision Engine and Unified Risk Evaluation Module for UPI Fraud Detection.
Implements policy mapping (ALLOW, MFA_REQUIRED, BLOCK_OR_FLAG) based on configurable thresholds
and provides the end-to-end RiskEngine class for real-time and batch transaction evaluation.
"""

from typing import Dict, Any, List, Optional, Tuple
import os
import yaml

from src.risk_engine.fraud_probability import convert_probability_to_risk_score
from src.risk_engine.risk_rules import (
    evaluate_transaction_risk,
    evaluate_behavioral_risk,
    evaluate_graph_risk,
    evaluate_device_location_risk
)
from src.risk_engine.risk_score import compute_final_risk_score, DEFAULT_WEIGHTS
from src.models.predict import FraudPredictor


class DecisionEngine:
    """
    Applies configurable risk thresholds to classify risk score into LOW, MEDIUM, or HIGH
    and maps each tier to an actionable operational decision:
      - LOW (0 - 39)    -> ALLOW
      - MEDIUM (40 - 69) -> MFA_REQUIRED
      - HIGH (70 - 100)  -> BLOCK_OR_FLAG
    """
    def __init__(
        self,
        low_max: float = 39.0,
        medium_max: float = 69.0
    ):
        if low_max >= medium_max:
            raise ValueError(f"low_max ({low_max}) must be strictly less than medium_max ({medium_max})")

        self.low_max = low_max
        self.medium_max = medium_max

    def decide(self, final_risk_score: float) -> Tuple[str, str]:
        """
        Maps numerical risk score to risk level and action decision.

        Args:
            final_risk_score: Score in range [0.0, 100.0].

        Returns:
            Tuple of (risk_level, decision)
        """
        score = max(0.0, min(100.0, float(final_risk_score)))

        if score <= self.low_max:
            return "LOW", "ALLOW"
        elif score <= self.medium_max:
            return "MEDIUM", "MFA_REQUIRED"
        else:
            return "HIGH", "BLOCK_OR_FLAG"


class RiskEngine:
    """
    Unified Risk Engine for UPI Fraud Detection.
    Coordinates GAT model inference, multi-dimensional risk rules, weighted scoring,
    and decision policy evaluation with complete rule traceability.
    """
    def __init__(
        self,
        config_path: str = "config.yaml",
        model_path: Optional[str] = None,
        graph_pt_path: Optional[str] = None
    ):
        # 1. Load configuration
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}

        risk_cfg = self.config.get("risk_engine", {})
        outputs_cfg = self.config.get("outputs", {})
        data_cfg = self.config.get("data", {})

        self.weights = risk_cfg.get("weights", DEFAULT_WEIGHTS)
        thresholds_cfg = risk_cfg.get("thresholds", {})
        self.low_max = thresholds_cfg.get("low_max", 39.0)
        self.medium_max = thresholds_cfg.get("medium_max", 69.0)
        self.rule_thresholds = risk_cfg.get("rule_thresholds", {})

        self.decision_engine = DecisionEngine(low_max=self.low_max, medium_max=self.medium_max)

        # 2. Initialize GAT model predictor
        m_path = model_path if model_path else outputs_cfg.get("model_file", "models/gat/gat_model.pt")
        g_path = graph_pt_path if graph_pt_path else data_cfg.get("graph_pt_path", "data/graph/graph_data.pt")

        if os.path.exists(m_path):
            self.predictor = FraudPredictor(model_path=m_path, graph_pt_path=g_path)
        else:
            self.predictor = None

    def evaluate_transaction(
        self,
        transaction: Dict[str, Any],
        fraud_probability: Optional[float] = None,
        dynamic_graph_features: Optional[Dict[str, Any]] = None,
        custom_edge_index_dict: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Executes end-to-end risk evaluation for a single UPI transaction.

        Args:
            transaction: Dictionary containing transaction features, telemetry, and entity IDs.
            fraud_probability: Optional pre-computed fraud probability [0.0, 1.0].
            dynamic_graph_features: Optional dictionary of dynamic graph structural metrics.
            custom_edge_index_dict: Optional causal edge dictionary for GAT message passing.

        Returns:
            Structured risk assessment dictionary with component breakdown and triggered rules.
        """
        txn_id = transaction.get("transaction_id", "UNKNOWN_TXN")

        # 1. Obtain GAT Model Fraud Probability
        if fraud_probability is not None:
            prob = float(fraud_probability)
        elif self.predictor is not None and all(
            str(transaction.get(field, "")).strip() for field in ("user_id", "merchant_id", "device_id", "location")
        ):
            prob = self.predictor.predict_transaction(
                transaction=transaction,
                dynamic_graph_features=dynamic_graph_features,
                custom_edge_index_dict=custom_edge_index_dict
            )
        else:
            prob = 0.0

        # Dimension 1: Model Risk Score
        model_risk = convert_probability_to_risk_score(prob)

        # Dimension 2: Transaction Risk Rules
        txn_risk, txn_rules = evaluate_transaction_risk(transaction, self.rule_thresholds)

        # Dimension 3: Temporal / Behavioral Risk Rules
        beh_risk, beh_rules = evaluate_behavioral_risk(transaction, self.rule_thresholds)

        # Dimension 4: Graph Structural Risk Rules
        dyn_graph_feats = dynamic_graph_features if dynamic_graph_features is not None else {}
        graph_risk, graph_rules = evaluate_graph_risk(transaction, dyn_graph_feats, self.rule_thresholds)

        # Dimension 5: Device / Location Risk Rules
        dev_loc_risk, dev_loc_rules = evaluate_device_location_risk(transaction, self.rule_thresholds)

        # 2. Compute Weighted Final Risk Score
        final_risk_score = compute_final_risk_score(
            model_risk=model_risk,
            transaction_risk=txn_risk,
            behavioral_risk=beh_risk,
            graph_risk=graph_risk,
            device_location_risk=dev_loc_risk,
            weights=self.weights
        )

        # 3. Determine Risk Level and Operational Decision
        risk_level, decision = self.decision_engine.decide(final_risk_score)

        all_triggered_rules = txn_rules + beh_rules + graph_rules + dev_loc_rules

        return {
            "transaction_id": txn_id,
            "fraud_probability": round(prob, 4),
            "component_scores": {
                "model_risk": round(model_risk, 2),
                "transaction_risk": round(txn_risk, 2),
                "behavioral_risk": round(beh_risk, 2),
                "graph_risk": round(graph_risk, 2),
                "device_location_risk": round(dev_loc_risk, 2)
            },
            "weights_used": self.weights,
            "final_risk_score": final_risk_score,
            "risk_level": risk_level,
            "decision": decision,
            "triggered_rules_count": len(all_triggered_rules),
            "triggered_rules": all_triggered_rules
        }
