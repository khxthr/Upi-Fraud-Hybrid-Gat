"""
Edge Builder Module for Heterogeneous UPI Graph Construction.
Builds typed edges between User, Merchant, Device, and Location entities,
retaining rich transaction-level attributes on relational links without collapsing events.
"""

from typing import List, Dict, Any, Tuple


def build_heterogeneous_edges(
    transactions: List[Dict[str, Any]],
    node_maps: Dict[str, Dict[str, int]]
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str, str], List[Tuple[int, int]]], Dict[Tuple[str, str, str], List[List[float]]]]:
    """
    Constructs relational edges for TRANSACTED_WITH, USED_DEVICE, and LOCATED_AT.

    Args:
        transactions: List of transaction feature records.
        node_maps: Dictionary mapping node_type to {original_entity_id: integer_index}.

    Returns:
        Tuple of:
          - edges_list: List of all edge dictionaries (for edges.csv)
          - edge_index_dict: Dictionary mapping (src_type, rel_type, dst_type) to list of (src_idx, dst_idx)
          - edge_attr_dict: Dictionary mapping (src_type, rel_type, dst_type) to list of numerical edge attributes
    """
    edges_list: List[Dict[str, Any]] = []

    edge_index_dict: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = {
        ("USER", "TRANSACTED_WITH", "MERCHANT"): [],
        ("USER", "USED_DEVICE", "DEVICE"): [],
        ("USER", "LOCATED_AT", "LOCATION"): []
    }

    edge_attr_dict: Dict[Tuple[str, str, str], List[List[float]]] = {
        ("USER", "TRANSACTED_WITH", "MERCHANT"): [],
        ("USER", "USED_DEVICE", "DEVICE"): [],
        ("USER", "LOCATED_AT", "LOCATION"): []
    }

    for r in transactions:
        u_str = r["user_id"]
        m_str = r["merchant_id"]
        d_str = r["device_id"]
        l_str = r["location"]

        u_idx = node_maps["USER"][u_str]
        m_idx = node_maps["MERCHANT"][m_str]
        d_idx = node_maps["DEVICE"][d_str]
        l_idx = node_maps["LOCATION"][l_str]

        tid = r["transaction_id"]
        amt = float(r["amount"])
        log_amt = float(r.get("log_amount", 0.0))
        tod = float(r.get("transaction_time_of_day", 0.0))
        time_since = float(r.get("time_since_last_transaction", -1.0))
        velocity = float(r.get("transaction_velocity", 0.0))
        ts_val = float(r.get("timestamp_seconds", tod * 3600.0))

        # Relational edge feature vector:
        # [amount, log_amount, timestamp_seconds, transaction_time_of_day, time_since_last_transaction, transaction_velocity]
        edge_attr = [amt, log_amt, ts_val, tod, time_since, velocity]

        # 1. USER -> MERCHANT (TRANSACTED_WITH)
        edges_list.append({
            "source_node": u_idx,
            "target_node": m_idx,
            "source_type": "USER",
            "target_type": "MERCHANT",
            "edge_type": "TRANSACTED_WITH",
            "transaction_id": tid,
            "timestamp_seconds": ts_val,
            "amount": amt,
            "log_amount": log_amt,
            "transaction_time_of_day": tod,
            "time_since_last_transaction": time_since,
            "transaction_velocity": velocity
        })
        edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")].append((u_idx, m_idx))
        edge_attr_dict[("USER", "TRANSACTED_WITH", "MERCHANT")].append(edge_attr)

        # 2. USER -> DEVICE (USED_DEVICE)
        edges_list.append({
            "source_node": u_idx,
            "target_node": d_idx,
            "source_type": "USER",
            "target_type": "DEVICE",
            "edge_type": "USED_DEVICE",
            "transaction_id": tid,
            "timestamp_seconds": ts_val,
            "amount": amt,
            "log_amount": log_amt,
            "transaction_time_of_day": tod,
            "time_since_last_transaction": time_since,
            "transaction_velocity": velocity
        })
        edge_index_dict[("USER", "USED_DEVICE", "DEVICE")].append((u_idx, d_idx))
        edge_attr_dict[("USER", "USED_DEVICE", "DEVICE")].append(edge_attr)

        # 3. USER -> LOCATION (LOCATED_AT)
        edges_list.append({
            "source_node": u_idx,
            "target_node": l_idx,
            "source_type": "USER",
            "target_type": "LOCATION",
            "edge_type": "LOCATED_AT",
            "transaction_id": tid,
            "timestamp_seconds": ts_val,
            "amount": amt,
            "log_amount": log_amt,
            "transaction_time_of_day": tod,
            "time_since_last_transaction": time_since,
            "transaction_velocity": velocity
        })
        edge_index_dict[("USER", "LOCATED_AT", "LOCATION")].append((u_idx, l_idx))
        edge_attr_dict[("USER", "LOCATED_AT", "LOCATION")].append(edge_attr)

    return edges_list, edge_index_dict, edge_attr_dict
