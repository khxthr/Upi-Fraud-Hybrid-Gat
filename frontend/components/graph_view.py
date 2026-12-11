"""
Graph View Component.
Formats graph topology, entity node degrees, and cold-start fallback indicators.
"""

from typing import Dict, Any, List


class GraphViewFormatter:
    """Formats graph topological context and missing-history alerts for the demonstration."""

    @classmethod
    def format_graph_context(cls, dyn_features: Dict[str, Any], is_unseen_merchant: bool = False) -> Dict[str, Any]:
        """
        Formats graph metrics and identifies if cold-start fallbacks were engaged.
        """
        user_deg = int(dyn_features.get("user_graph_degree", 0))
        merch_deg = int(dyn_features.get("merchant_connected_users_count", dyn_features.get("merchant_graph_in_degree", 0)))
        dev_users = int(dyn_features.get("shared_device_user_count", dyn_features.get("device_graph_degree", 0)))
        user_burst_30m = int(dyn_features.get("user_recent_graph_activity_30m", 0))

        is_cold_start = is_unseen_merchant or merch_deg == 0
        cold_start_notice = None

        if is_cold_start:
            cold_start_notice = (
                "⚠️ Cold-Start Merchant Notice: This merchant entity has no historical transactions in the knowledge graph. "
                "The Hybrid GAT dynamic graph encoder applied a fallback zero-vector representation ([0, 0, 0]) "
                "with an in-degree of 0. Prediction relies on tabular features, behavioral velocity, and validation-fitted calibration."
            )

        evidence_items = []
        if merch_deg > 0:
            evidence_items.append(f"Merchant connected to {merch_deg} distinct historical users in knowledge graph.")
        else:
            evidence_items.append("Merchant degree is 0 (unseen entity or cold-start fallback engaged).")

        if dev_users > 1:
            evidence_items.append(f"Device is shared across {dev_users} distinct user accounts (elevated risk).")
        else:
            evidence_items.append("Device dedicated to single user (low sharing degree).")

        if user_burst_30m > 3:
            evidence_items.append(f"High graph transaction burst: {user_burst_30m} transactions in past 30 minutes.")

        return {
            "user_graph_degree": user_deg,
            "merchant_graph_degree": merch_deg,
            "shared_device_users": dev_users,
            "user_burst_30m": user_burst_30m,
            "is_cold_start": is_cold_start,
            "cold_start_notice": cold_start_notice,
            "evidence_items": evidence_items,
        }
