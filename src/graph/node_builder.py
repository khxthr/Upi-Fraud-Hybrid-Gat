"""
Node Builder Module for Heterogeneous UPI Graph Construction.
Extracts and maps USER, MERCHANT, DEVICE, and LOCATION entity nodes,
assigning consistent zero-indexed integer IDs while preserving original entity metadata.
"""

from typing import List, Dict, Any, Tuple, Set
from collections import defaultdict


def build_heterogeneous_nodes(
    transactions: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, int]]]:
    """
    Constructs heterogeneous nodes for USER, MERCHANT, DEVICE, and LOCATION.

    Args:
        transactions: List of feature-engineered transaction records.

    Returns:
        Tuple of:
          - List of all node dictionaries (for nodes.csv)
          - Dictionary of node mappings by type: {node_type: {original_id: integer_index}}
    """
    node_maps: Dict[str, Dict[str, int]] = {
        "USER": {},
        "MERCHANT": {},
        "DEVICE": {},
        "LOCATION": {}
    }

    # Tracking node activity metrics
    user_txns = defaultdict(int)
    merchant_txns = defaultdict(int)
    device_txns = defaultdict(int)
    location_txns = defaultdict(int)

    user_merchants: Dict[str, Set[str]] = defaultdict(set)
    user_devices: Dict[str, Set[str]] = defaultdict(set)
    user_locations: Dict[str, Set[str]] = defaultdict(set)
    merchant_users: Dict[str, Set[str]] = defaultdict(set)
    device_users: Dict[str, Set[str]] = defaultdict(set)
    location_users: Dict[str, Set[str]] = defaultdict(set)

    # First pass: map entity IDs to zero-indexed indices per node type
    for r in transactions:
        u = r["user_id"]
        m = r["merchant_id"]
        d = r["device_id"]
        l = r["location"]

        if u not in node_maps["USER"]:
            node_maps["USER"][u] = len(node_maps["USER"])
        if m not in node_maps["MERCHANT"]:
            node_maps["MERCHANT"][m] = len(node_maps["MERCHANT"])
        if d not in node_maps["DEVICE"]:
            node_maps["DEVICE"][d] = len(node_maps["DEVICE"])
        if l not in node_maps["LOCATION"]:
            node_maps["LOCATION"][l] = len(node_maps["LOCATION"])

        user_txns[u] += 1
        merchant_txns[m] += 1
        device_txns[d] += 1
        location_txns[l] += 1

        user_merchants[u].add(m)
        user_devices[u].add(d)
        user_locations[u].add(l)
        merchant_users[m].add(u)
        device_users[d].add(u)
        location_users[l].add(u)

    nodes_list: List[Dict[str, Any]] = []

    # Build USER nodes
    for orig_id, idx in node_maps["USER"].items():
        txn_cnt = user_txns[orig_id]
        nodes_list.append({
            "node_id": idx,
            "node_type": "USER",
            "original_entity_id": orig_id,
            "transaction_count": txn_cnt,
            "connected_users_count": 0,
            "connected_merchants_count": len(user_merchants[orig_id]),
            "connected_devices_count": len(user_devices[orig_id]),
            "connected_locations_count": len(user_locations[orig_id]),
            "in_degree": 0,
            "out_degree": txn_cnt * 3  # (to merchant, device, location per txn)
        })

    # Build MERCHANT nodes
    for orig_id, idx in node_maps["MERCHANT"].items():
        txn_cnt = merchant_txns[orig_id]
        nodes_list.append({
            "node_id": idx,
            "node_type": "MERCHANT",
            "original_entity_id": orig_id,
            "transaction_count": txn_cnt,
            "connected_users_count": len(merchant_users[orig_id]),
            "connected_merchants_count": 0,
            "connected_devices_count": 0,
            "connected_locations_count": 0,
            "in_degree": txn_cnt,
            "out_degree": 0
        })

    # Build DEVICE nodes
    for orig_id, idx in node_maps["DEVICE"].items():
        txn_cnt = device_txns[orig_id]
        nodes_list.append({
            "node_id": idx,
            "node_type": "DEVICE",
            "original_entity_id": orig_id,
            "transaction_count": txn_cnt,
            "connected_users_count": len(device_users[orig_id]),
            "connected_merchants_count": 0,
            "connected_devices_count": 0,
            "connected_locations_count": 0,
            "in_degree": txn_cnt,
            "out_degree": 0
        })

    # Build LOCATION nodes
    for orig_id, idx in node_maps["LOCATION"].items():
        txn_cnt = location_txns[orig_id]
        nodes_list.append({
            "node_id": idx,
            "node_type": "LOCATION",
            "original_entity_id": orig_id,
            "transaction_count": txn_cnt,
            "connected_users_count": len(location_users[orig_id]),
            "connected_merchants_count": 0,
            "connected_devices_count": 0,
            "connected_locations_count": 0,
            "in_degree": txn_cnt,
            "out_degree": 0
        })

    return nodes_list, node_maps


def get_cold_start_vector(node_type: str) -> List[float]:
    """Returns the explicit cold-start zero default vector for unseen entities."""
    if node_type == "USER":
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    elif node_type in ("MERCHANT", "DEVICE", "LOCATION"):
        return [0.0, 0.0, 0.0]
    else:
        raise ValueError(f"Unknown node type: {node_type}")
