"""
Explanation Generator Module for UPI Fraud Detection.
Coordinates FeatureExplainer, GraphExplainer, and RiskEngine to generate
structured, deterministic, causal, and human-readable transaction explanations.
"""

from typing import Dict, Any, List, Optional
import os

from src.risk_engine.decision_engine import RiskEngine
from src.explainability.feature_explanation import FeatureExplainer
from src.explainability.graph_explanation import GraphExplainer


class ExplanationGenerator:
    """
    Unified Explanation Engine that explains why a transaction received
    its specific GAT fraud probability, risk score, and operational decision.
    """
    def __init__(
        self,
        risk_engine: Optional[RiskEngine] = None,
        config_path: str = "config.yaml"
    ):
        self.risk_engine = risk_engine if risk_engine is not None else RiskEngine(config_path=config_path)
        self.feature_explainer = FeatureExplainer()
        self.graph_explainer = GraphExplainer()

    def _generate_narrative_summary(
        self,
        decision: str,
        risk_level: str,
        final_risk_score: float,
        fraud_prob: float,
        top_factors: List[Dict[str, Any]]
    ) -> str:
        """
        Dynamically constructs a natural-language summary based on observed evidence.

        Args:
            decision: Operational action ('ALLOW', 'MFA_REQUIRED', 'BLOCK_OR_FLAG').
            risk_level: Risk classification ('LOW', 'MEDIUM', 'HIGH').
            final_risk_score: Numerical risk score [0, 100].
            fraud_prob: Model probability [0, 1].
            top_factors: Ranked list of top contributing risk factors.

        Returns:
            Human-readable explanation string.
        """
        prob_pct = f"{fraud_prob * 100:.1f}%"
        score_str = f"{final_risk_score:.1f}/100"

        if not top_factors:
            factor_clause = "no major transaction, behavioral, or topological risk indicators were detected"
        else:
            factor_names = [f["factor"].lower() for f in top_factors[:3]]
            if len(factor_names) == 1:
                factor_clause = factor_names[0]
            elif len(factor_names) == 2:
                factor_clause = f"{factor_names[0]} and {factor_names[1]}"
            else:
                factor_clause = f"{factor_names[0]}, {factor_names[1]}, and {factor_names[2]}"

        if risk_level == "LOW":
            return (
                f"LOW RISK — ALLOW (Score: {score_str}, GAT Probability: {prob_pct}). "
                f"The transaction conforms to normal baseline patterns; {factor_clause}. "
                "Standard seamless payment authorization recommended."
            )
        elif risk_level == "MEDIUM":
            return (
                f"MEDIUM RISK — MFA REQUIRED (Score: {score_str}, GAT Probability: {prob_pct}). "
                f"The transaction shows elevated suspicion primarily driven by {factor_clause}. "
                "Step-up authentication (OTP or biometric verification) is required before approval."
            )
        else:  # HIGH
            return (
                f"HIGH RISK — BLOCK_OR_FLAG (Score: {score_str}, GAT Probability: {prob_pct}). "
                f"The transaction exhibits critical risk indicators including {factor_clause}. "
                "Transaction should be blocked or flagged for immediate security review."
            )

    def explain_transaction(
        self,
        transaction: Dict[str, Any],
        risk_assessment: Optional[Dict[str, Any]] = None,
        fraud_probability: Optional[float] = None,
        dynamic_graph_features: Optional[Dict[str, Any]] = None,
        custom_edge_index_dict: Optional[Dict] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Generates an end-to-end, structured, causal explanation for a single UPI transaction.

        Args:
            transaction: Observable transaction dictionary.
            risk_assessment: Optional pre-computed risk assessment from RiskEngine.
            fraud_probability: Optional pre-computed GAT fraud probability.
            dynamic_graph_features: Optional dynamic pre-transaction graph metrics.
            custom_edge_index_dict: Optional causal edge indices.
            top_k: Number of top contributing factors to highlight.

        Returns:
            Complete explanation payload dictionary.
        """
        # 1. Run or extract Risk Engine assessment
        if risk_assessment is None:
            risk_assessment = self.risk_engine.evaluate_transaction(
                transaction=transaction,
                fraud_probability=fraud_probability,
                dynamic_graph_features=dynamic_graph_features,
                custom_edge_index_dict=custom_edge_index_dict
            )

        txn_id = risk_assessment.get("transaction_id", transaction.get("transaction_id", "UNKNOWN_TXN"))
        prob = float(risk_assessment.get("fraud_probability", 0.0))
        final_score = float(risk_assessment.get("final_risk_score", 0.0))
        risk_level = risk_assessment.get("risk_level", "LOW")
        decision = risk_assessment.get("decision", "ALLOW")
        component_scores = risk_assessment.get("component_scores", {})
        triggered_rules = risk_assessment.get("triggered_rules", [])

        # 2. Extract and prioritize feature-based explanatory factors
        factors = self.feature_explainer.extract_factors_from_rules(triggered_rules)
        top_factors = self.feature_explainer.get_top_factors(factors, top_k=top_k)
        local_sensitivity = self.feature_explainer.compute_local_sensitivity(
            transaction=transaction,
            triggered_rules=triggered_rules,
            final_risk_score=final_score
        )

        # 3. Extract dynamic graph topological evidence and attention context
        dyn_feats = dynamic_graph_features if dynamic_graph_features is not None else {}
        graph_evidence = self.graph_explainer.extract_graph_evidence(transaction, dyn_feats)
        model_attention = self.graph_explainer.get_model_attention_context(transaction, prob)

        # 4. Synthesize dynamic natural language explanation
        narrative_summary = self._generate_narrative_summary(
            decision=decision,
            risk_level=risk_level,
            final_risk_score=final_score,
            fraud_prob=prob,
            top_factors=top_factors
        )

        # 5. Compile structured audit output
        return {
            "transaction_id": txn_id,
            "fraud_probability": round(prob, 4),
            "final_risk_score": round(final_score, 2),
            "risk_level": risk_level,
            "decision": decision,
            "summary": narrative_summary,
            "top_factors": top_factors,
            "graph_evidence": graph_evidence,
            "triggered_rules": triggered_rules,
            "component_scores": component_scores,
            "model_attention": model_attention,
            "local_sensitivity": local_sensitivity,
            "limitations": [
                "Explanations reflect observed pre-transaction telemetry and dynamic graph state.",
                "Target label (is_fraud) and target-surrogate features (handle_unverified) were excluded to maintain zero leakage.",
                "GAT model representations indicate statistical association and structural weighting rather than counterfactual causality.",
                "Receiver account nodes are not separately instantiated due to dataset entity limitations."
            ]
        }
