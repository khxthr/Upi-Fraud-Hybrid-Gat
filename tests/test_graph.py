"""
Unit tests for the Heterogeneous Graph Construction stage in UPI Fraud Detection.
"""

import os
import csv
import torch
import pytest
from torch_geometric.data import HeteroData

from src.graph.node_builder import build_heterogeneous_nodes
from src.graph.edge_builder import build_heterogeneous_edges
from src.graph.graph_features import compute_dynamic_graph_features
from src.graph.temporal_graph import DynamicUPIGraph
from src.graph.graph_builder import construct_upi_graph


@pytest.fixture
def sample_transactions():
    return [
        {
            "transaction_id": "T1",
            "user_id": "U1",
            "merchant_id": "M1",
            "device_id": "D1",
            "location": "L1",
            "amount": "500.0",
            "log_amount": "6.216",
            "transaction_time_of_day": "10",
            "timestamp_seconds": "36000.0",
            "time_since_last_transaction": "-1.0",
            "transaction_velocity": "1.0",
            "is_fraud": "0"
        },
        {
            "transaction_id": "T2",
            "user_id": "U1",
            "merchant_id": "M2",
            "device_id": "D1",
            "location": "L1",
            "amount": "1200.0",
            "log_amount": "7.091",
            "transaction_time_of_day": "11",
            "timestamp_seconds": "39600.0",
            "time_since_last_transaction": "3600.0",
            "transaction_velocity": "2.0",
            "is_fraud": "1"
        },
        {
            "transaction_id": "T3",
            "user_id": "U2",
            "merchant_id": "M1",
            "device_id": "D2",
            "location": "L2",
            "amount": "300.0",
            "log_amount": "5.707",
            "transaction_time_of_day": "12",
            "timestamp_seconds": "43200.0",
            "time_since_last_transaction": "-1.0",
            "transaction_velocity": "1.0",
            "is_fraud": "0"
        }
    ]


def test_build_heterogeneous_nodes(sample_transactions):
    nodes_list, node_maps = build_heterogeneous_nodes(sample_transactions)

    # Check node types present
    node_types = {n["node_type"] for n in nodes_list}
    assert node_types == {"USER", "MERCHANT", "DEVICE", "LOCATION"}

    # Check counts
    assert len(node_maps["USER"]) == 2  # U1, U2
    assert len(node_maps["MERCHANT"]) == 2  # M1, M2
    assert len(node_maps["DEVICE"]) == 2  # D1, D2
    assert len(node_maps["LOCATION"]) == 2  # L1, L2
    assert len(nodes_list) == 8

    # Metadata preservation
    user_nodes = [n for n in nodes_list if n["node_type"] == "USER"]
    assert user_nodes[0]["original_entity_id"] == "U1"
    assert user_nodes[0]["transaction_count"] == 2
    assert user_nodes[0]["connected_merchants_count"] == 2
    assert user_nodes[0]["connected_devices_count"] == 1


def test_build_heterogeneous_edges(sample_transactions):
    _, node_maps = build_heterogeneous_nodes(sample_transactions)
    edges_list, edge_index_dict, edge_attr_dict = build_heterogeneous_edges(sample_transactions, node_maps)

    # Check edge counts (3 transactions * 3 edge types = 9 edges)
    assert len(edges_list) == 9
    assert len(edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")]) == 3
    assert len(edge_index_dict[("USER", "USED_DEVICE", "DEVICE")]) == 3
    assert len(edge_index_dict[("USER", "LOCATED_AT", "LOCATION")]) == 3

    # Check transaction preservation
    tx_ids = [e["transaction_id"] for e in edges_list if e["edge_type"] == "TRANSACTED_WITH"]
    assert tx_ids == ["T1", "T2", "T3"]


def test_dynamic_graph_features_leakage_free(sample_transactions):
    dyn_features = compute_dynamic_graph_features(sample_transactions)
    assert len(dyn_features) == 3
    assert len(dyn_features[0]) == 18

    # For T1 (first txn for U1, M1, D1, L1): all historical degrees must be 0
    t1_feat = dyn_features[0]
    assert t1_feat["user_graph_degree"] == 0
    assert t1_feat["merchant_graph_in_degree"] == 0
    assert t1_feat["device_graph_degree"] == 0
    assert t1_feat["location_graph_degree"] == 0
    assert t1_feat["shared_device_user_count"] == 0

    # For T2 (second txn for U1, using same device D1, but new merchant M2):
    t2_feat = dyn_features[1]
    assert t2_feat["user_graph_degree"] == 3  # (had 3 edges from T1)
    assert t2_feat["merchant_graph_in_degree"] == 0  # M2 is seen for first time
    assert t2_feat["device_graph_degree"] == 1  # D1 was seen once
    assert t2_feat["shared_device_user_count"] == 1  # U1 used D1 before
    assert t2_feat["user_connected_merchants_count"] == 1  # M1 was visited before

    # For T3 (first txn for U2, transacting with M1 who was visited in T1):
    t3_feat = dyn_features[2]
    assert t3_feat["user_graph_degree"] == 0
    assert t3_feat["merchant_graph_in_degree"] == 1  # M1 was visited by U1 in T1
    assert t3_feat["merchant_connected_users_count"] == 1


def test_dynamic_graph_features_sort_transactions_chronologically():
    out_of_order = [
        {
            "transaction_id": "T2",
            "user_id": "U1",
            "merchant_id": "M2",
            "device_id": "D1",
            "location": "L1",
            "timestamp_seconds": 39600.0,
            "transaction_time_of_day": 11,
        },
        {
            "transaction_id": "T1",
            "user_id": "U1",
            "merchant_id": "M1",
            "device_id": "D1",
            "location": "L1",
            "timestamp_seconds": 36000.0,
            "transaction_time_of_day": 10,
        },
    ]

    dyn_features = compute_dynamic_graph_features(out_of_order)
    assert [feat["transaction_id"] for feat in dyn_features] == ["T1", "T2"]
    assert dyn_features[1]["user_graph_degree"] == 3


def test_dynamic_upi_graph_class(sample_transactions):
    graph = DynamicUPIGraph()
    for txn in sample_transactions:
        graph.add_transaction_event(txn)

    summary = graph.get_summary()
    assert summary["users"] == 2
    assert summary["merchants"] == 2
    assert summary["devices"] == 2
    assert summary["locations"] == 2
    assert summary["total_edges"] == 9


@pytest.mark.skipif(
    not (os.path.exists("data/graph/nodes.csv") and os.path.exists("data/graph/edges.csv") and os.path.exists("data/graph/graph_data.pt")),
    reason="Generated graph dataset artifacts not present locally"
)
def test_full_pipeline_artifacts():
    # Verify generated artifacts on dataset
    assert os.path.exists("data/graph/nodes.csv")
    assert os.path.exists("data/graph/edges.csv")
    assert os.path.exists("data/graph/graph_data.pt")

    # Load and verify graph_data.pt
    payload = torch.load("data/graph/graph_data.pt", weights_only=False)
    assert "hetero_data" in payload
    assert isinstance(payload["hetero_data"], HeteroData)
    assert payload["transaction_features"].shape[0] == 26393
    assert payload["transaction_labels"].shape[0] == 26393
    assert len(payload["transaction_ids"]) == 26393

    # Verify nodes.csv and edges.csv row counts
    with open("data/graph/nodes.csv", mode="r") as f:
        node_rows = sum(1 for _ in f) - 1
    assert node_rows == 33047

    with open("data/graph/edges.csv", mode="r") as f:
        edge_rows = sum(1 for _ in f) - 1
    assert edge_rows == 79179  # 26393 * 3
