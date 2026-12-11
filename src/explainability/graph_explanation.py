"""
Graph-Based Explanation Module for UPI Fraud Detection.
Analyzes dynamic topological graph features and heterogeneous GAT relational context
strictly using pre-transaction historical graph states without future leakage.
"""

from typing import Dict, Any, List, Optional


class GraphEvidence:
    """Encapsulates a single piece of structural graph evidence."""
    def __init__(
        self,
        factor: str,
        observed_value: Any,
        historical_context: str,
        risk_implication: str,
        category: str = "graph_topology"
    ):
        self.factor = factor
        self.observed_value = observed_value
        self.historical_context = historical_context
        self.risk_implication = risk_implication
        self.category = category

    def to_dict(self) -> Dict[str, Any]:
        return {
            "factor": self.factor,
            "observed_value": self.observed_value,
            "historical_context": self.historical_context,
            "risk_implication": self.risk_implication,
            "category": self.category
        }


class GraphExplainer:
    """
    Evaluates dynamic graph features and relational topology between
    USER, MERCHANT, DEVICE, and LOCATION entities to explain graph-driven risk.
    """
    def __init__(self):
        pass

    def extract_graph_evidence(
        self,
        transaction: Dict[str, Any],
        dynamic_graph_features: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Extracts causal graph topological evidence from dynamic graph features.

        Args:
            transaction: Transaction feature dictionary.
            dynamic_graph_features: Dynamic graph features computed strictly prior to current transaction.

        Returns:
            List of structured graph evidence dictionaries.
        """
        evidence_list: List[GraphEvidence] = []
        dyn = dynamic_graph_features if dynamic_graph_features is not None else {}

        # 1. Extract observable pre-transaction graph metrics (with graceful fallbacks)
        shared_dev = float(dyn.get("shared_device_user_count", transaction.get("shared_device_user_count", 0.0)))
        um_past = float(dyn.get("user_merchant_past_transacted_count", transaction.get("user_merchant_past_transacted_count", -1.0)))
        u_burst = float(dyn.get("user_recent_graph_activity_30m", transaction.get("user_recent_graph_activity_30m", 0.0)))
        d_burst = float(dyn.get("device_recent_graph_activity_30m", transaction.get("device_recent_graph_activity_30m", 0.0)))
        m_burst = float(dyn.get("merchant_recent_graph_activity_30m", transaction.get("merchant_recent_graph_activity_30m", 0.0)))
        d_deg = float(dyn.get("device_graph_degree", transaction.get("device_graph_degree", 0.0)))
        u_deg = float(dyn.get("user_graph_degree", transaction.get("user_graph_degree", 0.0)))
        m_users = float(dyn.get("merchant_connected_users_count", transaction.get("merchant_connected_users_count", 0.0)))

        amount = float(transaction.get("amount", 0.0))

        # Check: Multi-User Device Sharing (Device Farming indicator)
        if shared_dev >= 5.0:
            evidence_list.append(GraphEvidence(
                factor="Critical Multi-User Device Farming Hub",
                observed_value=int(shared_dev),
                historical_context=f"Device hardware has been utilized by {int(shared_dev)} distinct user accounts prior to this transaction.",
                risk_implication="High indicator of organized UPI fraud syndicates or hardware emulator multi-accounting."
            ))
        elif shared_dev >= 3.0:
            evidence_list.append(GraphEvidence(
                factor="Multi-User Shared Device Hardware",
                observed_value=int(shared_dev),
                historical_context=f"Device hardware is shared across {int(shared_dev)} distinct user accounts.",
                risk_implication="Elevated risk of device compromise or shared credential misuse."
            ))

        # Check: First-Time User-Merchant Relationship
        if um_past == 0.0:
            evidence_list.append(GraphEvidence(
                factor="First-Time User-Merchant Relationship",
                observed_value=0,
                historical_context="No previous transaction edges exist between this user and merchant in the historical graph.",
                risk_implication="Novel payment relationship with no prior established trust baseline."
            ))
        elif um_past > 0.0:
            evidence_list.append(GraphEvidence(
                factor="Established User-Merchant Relationship",
                observed_value=int(um_past),
                historical_context=f"User has previously completed {int(um_past)} transaction(s) with this merchant.",
                risk_implication="Positive historical relationship establishing recurring transaction context."
            ))

        # Check: 30-Minute Burst Activity in Graph Subgraph
        if u_burst >= 5.0:
            evidence_list.append(GraphEvidence(
                factor="User Rapid Graph Activity Burst",
                observed_value=int(u_burst),
                historical_context=f"User node initiated {int(u_burst)} distinct transactions in the preceding 30-minute temporal window.",
                risk_implication="Indicates rapid automated script execution or account takeover cash-out."
            ))

        if d_burst >= 5.0:
            evidence_list.append(GraphEvidence(
                factor="Device Rapid Graph Activity Burst",
                observed_value=int(d_burst),
                historical_context=f"Device hardware processed {int(d_burst)} transactions across accounts in the preceding 30-minute window.",
                risk_implication="Device is operating at high transaction frequency across user accounts."
            ))

        if m_burst >= 10.0:
            evidence_list.append(GraphEvidence(
                factor="Merchant High Inbound Payment Spike",
                observed_value=int(m_burst),
                historical_context=f"Merchant received {int(m_burst)} inbound payments within a 30-minute temporal window.",
                risk_implication="Inbound transaction volume surge on merchant receiving endpoint."
            ))

        # Check: High Degree Device Hub
        if d_deg >= 10.0:
            evidence_list.append(GraphEvidence(
                factor="High Degree Device Topological Hub",
                observed_value=int(d_deg),
                historical_context=f"Device node has accumulated {int(d_deg)} total incident edges in the historical graph.",
                risk_implication="Central graph position indicating high-connectivity hardware hub."
            ))

        # Fallback if no specific anomalies triggered
        if not evidence_list:
            evidence_list.append(GraphEvidence(
                factor="Standard Topological Connectivity",
                observed_value=1,
                historical_context="Entity connections (User, Merchant, Device, Location) align with standard sparse graph topology.",
                risk_implication="No anomalous graph clustering or multi-user device hubs detected."
            ))

        return [e.to_dict() for e in evidence_list]

    def get_model_attention_context(
        self,
        transaction: Dict[str, Any],
        gat_fraud_prob: float
    ) -> Dict[str, Any]:
        """
        Summarizes relational GAT model entity context with appropriate academic framing.

        Args:
            transaction: Transaction dictionary with entity IDs.
            gat_fraud_prob: Predicted GAT probability.

        Returns:
            Dictionary containing entity relationship context and model interpretability framing.
        """
        u_id = transaction.get("user_id", "UNKNOWN_USER")
        m_id = transaction.get("merchant_id", "UNKNOWN_MERCHANT")
        d_id = transaction.get("device_id", "UNKNOWN_DEVICE")
        l_id = transaction.get("location", "UNKNOWN_LOCATION")

        return {
            "entity_subgraph": {
                "user": u_id,
                "merchant": m_id,
                "device": d_id,
                "location": l_id
            },
            "gat_relational_influence": [
                {
                    "relation": "USER -> TRANSACTED_WITH -> MERCHANT",
                    "status": "Evaluated by GATv2Conv Multi-Relational Block",
                    "influence_interpretation": "Influential in capturing counterparty commercial risk representations."
                },
                {
                    "relation": "USER -> USED_DEVICE -> DEVICE",
                    "status": "Evaluated by GATv2Conv Multi-Relational Block",
                    "influence_interpretation": "Influential in capturing multi-user hardware sharing and device spoofing patterns."
                },
                {
                    "relation": "USER -> LOCATED_AT -> LOCATION",
                    "status": "Evaluated by GATv2Conv Multi-Relational Block",
                    "influence_interpretation": "Influential in capturing geographical dispersion and regional anomaly patterns."
                }
            ],
            "interpretability_notice": (
                "GAT attention weights represent neural representation weighting across heterogeneous "
                "graph relations and reflect model importance rather than direct counterfactual causation."
            )
        }
