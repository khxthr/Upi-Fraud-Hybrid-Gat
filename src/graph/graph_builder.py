"""
Graph Builder Module for UPI Fraud Detection.
Orchestrates end-to-end heterogeneous graph construction, node/edge generation,
dynamic leakage-free graph feature engineering, and PyG HeteroData serialization.
"""

import os
import csv
import pickle
from typing import List, Dict, Any, Tuple
import networkx as nx

from src.graph.node_builder import build_heterogeneous_nodes
from src.graph.edge_builder import build_heterogeneous_edges
from src.graph.graph_features import compute_dynamic_graph_features


def construct_upi_graph(
    features_path: str = "data/processed/transaction_features.csv",
    nodes_output_path: str = "data/graph/nodes.csv",
    edges_output_path: str = "data/graph/edges.csv",
    graph_pt_output_path: str = "data/graph/graph_data.pt"
) -> Dict[str, Any]:
    """
    Constructs the complete heterogeneous UPI transaction graph and exports all graph artifacts.

    Args:
        features_path: Path to transaction_features.csv.
        nodes_output_path: Destination path for nodes.csv.
        edges_output_path: Destination path for edges.csv.
        graph_pt_output_path: Destination path for graph_data.pt.

    Returns:
        Dictionary containing comprehensive graph statistics and metadata.
    """
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Feature dataset not found at: {features_path}")

    # 1. Load transaction features
    with open(features_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        transactions = list(reader)

    # 2. Build Heterogeneous Nodes (USER, MERCHANT, DEVICE, LOCATION)
    nodes_list, node_maps = build_heterogeneous_nodes(transactions)

    # 3. Build Heterogeneous Edges (TRANSACTED_WITH, USED_DEVICE, LOCATED_AT)
    edges_list, edge_index_dict, edge_attr_dict = build_heterogeneous_edges(transactions, node_maps)

    # 4. Compute Dynamic Graph Features per transaction (strict temporal order)
    dynamic_graph_feats = compute_dynamic_graph_features(transactions)

    # 5. Save data/graph/nodes.csv
    os.makedirs(os.path.dirname(nodes_output_path), exist_ok=True)
    node_fields = list(nodes_list[0].keys())
    with open(nodes_output_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=node_fields)
        writer.writeheader()
        writer.writerows(nodes_list)

    # 6. Save data/graph/edges.csv
    os.makedirs(os.path.dirname(edges_output_path), exist_ok=True)
    edge_fields = list(edges_list[0].keys())
    with open(edges_output_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=edge_fields)
        writer.writeheader()
        writer.writerows(edges_list)

    # 7. Extract feature matrix, labels, and metadata
    id_cols = {"transaction_id", "user_id", "merchant_id", "device_id", "location"}
    feature_cols = [c for c in transactions[0].keys() if c not in id_cols and c != "is_fraud"]

    txn_features_matrix = [
        [float(r[col]) for col in feature_cols]
        for r in transactions
    ]
    txn_labels = [int(r["is_fraud"]) for r in transactions]
    txn_ids = [r["transaction_id"] for r in transactions]

    # Node summary feature matrices
    user_node_features = [
        [float(n["transaction_count"]), float(n["connected_merchants_count"]), float(n["connected_devices_count"]), float(n["connected_locations_count"]), float(n["out_degree"])]
        for n in nodes_list if n["node_type"] == "USER"
    ]
    merchant_node_features = [
        [float(n["transaction_count"]), float(n["connected_users_count"]), float(n["in_degree"])]
        for n in nodes_list if n["node_type"] == "MERCHANT"
    ]
    device_node_features = [
        [float(n["transaction_count"]), float(n["connected_users_count"]), float(n["in_degree"])]
        for n in nodes_list if n["node_type"] == "DEVICE"
    ]
    location_node_features = [
        [float(n["transaction_count"]), float(n["connected_users_count"]), float(n["in_degree"])]
        for n in nodes_list if n["node_type"] == "LOCATION"
    ]

    graph_payload = {
        "num_nodes_dict": {
            "USER": len(node_maps["USER"]),
            "MERCHANT": len(node_maps["MERCHANT"]),
            "DEVICE": len(node_maps["DEVICE"]),
            "LOCATION": len(node_maps["LOCATION"])
        },
        "x_dict": {
            "USER": user_node_features,
            "MERCHANT": merchant_node_features,
            "DEVICE": device_node_features,
            "LOCATION": location_node_features
        },
        "edge_index_dict": {
            ("USER", "TRANSACTED_WITH", "MERCHANT"): [
                [src for src, dst in edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")]],
                [dst for src, dst in edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")]]
            ],
            ("USER", "USED_DEVICE", "DEVICE"): [
                [src for src, dst in edge_index_dict[("USER", "USED_DEVICE", "DEVICE")]],
                [dst for src, dst in edge_index_dict[("USER", "USED_DEVICE", "DEVICE")]]
            ],
            ("USER", "LOCATED_AT", "LOCATION"): [
                [src for src, dst in edge_index_dict[("USER", "LOCATED_AT", "LOCATION")]],
                [dst for src, dst in edge_index_dict[("USER", "LOCATED_AT", "LOCATION")]]
            ],
            # Reverse edge indices for bidirectional message passing in GAT
            ("MERCHANT", "REV_TRANSACTED_WITH", "USER"): [
                [dst for src, dst in edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")]],
                [src for src, dst in edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")]]
            ],
            ("DEVICE", "REV_USED_DEVICE", "USER"): [
                [dst for src, dst in edge_index_dict[("USER", "USED_DEVICE", "DEVICE")]],
                [src for src, dst in edge_index_dict[("USER", "USED_DEVICE", "DEVICE")]]
            ],
            ("LOCATION", "REV_LOCATED_AT", "USER"): [
                [dst for src, dst in edge_index_dict[("USER", "LOCATED_AT", "LOCATION")]],
                [src for src, dst in edge_index_dict[("USER", "LOCATED_AT", "LOCATION")]]
            ]
        },
        "edge_attr_dict": edge_attr_dict,
        "transaction_features": txn_features_matrix,
        "transaction_feature_names": feature_cols,
        "transaction_labels": txn_labels,
        "transaction_ids": txn_ids,
        "node_maps": node_maps,
        "dynamic_graph_features": dynamic_graph_feats
    }

    # 8. Save graph_data.pt (PyG HeteroData + Tensor Dictionary)
    os.makedirs(os.path.dirname(graph_pt_output_path), exist_ok=True)
    try:
        import torch
        from torch_geometric.data import HeteroData

        # Instantiate HeteroData object
        data = HeteroData()
        for node_type, x_mat in graph_payload["x_dict"].items():
            data[node_type].x = torch.tensor(x_mat, dtype=torch.float32)
            data[node_type].num_nodes = len(x_mat)

        for edge_rel, indices in graph_payload["edge_index_dict"].items():
            data[edge_rel].edge_index = torch.tensor(indices, dtype=torch.long)
            if edge_rel in edge_attr_dict and len(edge_attr_dict[edge_rel]) > 0:
                data[edge_rel].edge_attr = torch.tensor(edge_attr_dict[edge_rel], dtype=torch.float32)

        data.transaction_features = torch.tensor(txn_features_matrix, dtype=torch.float32)
        data.transaction_labels = torch.tensor(txn_labels, dtype=torch.long)
        data.transaction_ids = txn_ids
        data.feature_names = feature_cols
        data.node_maps = node_maps

        # Save both full HeteroData and torch tensor dictionary
        torch_payload = {
            "hetero_data": data,
            "num_nodes_dict": graph_payload["num_nodes_dict"],
            "x_dict": data.x_dict,
            "edge_index_dict": data.edge_index_dict,
            "edge_attr_dict": {
                k: torch.tensor(v, dtype=torch.float32) for k, v in edge_attr_dict.items()
            },
            "transaction_features": data.transaction_features,
            "transaction_labels": data.transaction_labels,
            "transaction_ids": txn_ids,
            "feature_names": feature_cols,
            "node_maps": node_maps,
            "dynamic_graph_features": dynamic_graph_feats
        }
        torch.save(torch_payload, graph_pt_output_path)
    except Exception:
        with open(graph_pt_output_path, "wb") as f:
            pickle.dump(graph_payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 9. Graph Analysis and Connectivity via NetworkX
    G = nx.Graph()
    for u_id in node_maps["USER"].keys():
        G.add_node(f"USER_{u_id}", node_type="USER")
    for m_id in node_maps["MERCHANT"].keys():
        G.add_node(f"MERCHANT_{m_id}", node_type="MERCHANT")
    for d_id in node_maps["DEVICE"].keys():
        G.add_node(f"DEVICE_{d_id}", node_type="DEVICE")
    for l_id in node_maps["LOCATION"].keys():
        G.add_node(f"LOCATION_{l_id}", node_type="LOCATION")

    for r in transactions:
        u_node = f"USER_{r['user_id']}"
        m_node = f"MERCHANT_{r['merchant_id']}"
        d_node = f"DEVICE_{r['device_id']}"
        l_node = f"LOCATION_{r['location']}"
        G.add_edge(u_node, m_node)
        G.add_edge(u_node, d_node)
        G.add_edge(u_node, l_node)

    num_connected_components = nx.number_connected_components(G)
    num_isolates = nx.number_of_isolates(G)

    user_cnt = len(node_maps["USER"])
    merch_cnt = len(node_maps["MERCHANT"])
    dev_cnt = len(node_maps["DEVICE"])
    loc_cnt = len(node_maps["LOCATION"])
    total_nodes = user_cnt + merch_cnt + dev_cnt + loc_cnt

    n_transacted = len(edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")])
    n_device = len(edge_index_dict[("USER", "USED_DEVICE", "DEVICE")])
    n_location = len(edge_index_dict[("USER", "LOCATED_AT", "LOCATION")])
    total_edges = n_transacted + n_device + n_location

    stats = {
        "user_nodes": user_cnt,
        "merchant_nodes": merch_cnt,
        "device_nodes": dev_cnt,
        "location_nodes": loc_cnt,
        "total_nodes": total_nodes,
        "transacted_with_edges": n_transacted,
        "used_device_edges": n_device,
        "located_at_edges": n_location,
        "total_edges": total_edges,
        "avg_user_degree": round((n_transacted + n_device + n_location) / user_cnt, 2),
        "avg_merchant_degree": round(n_transacted / merch_cnt, 2),
        "avg_device_degree": round(n_device / dev_cnt, 2),
        "avg_location_degree": round(n_location / loc_cnt, 2),
        "represented_transactions": len(transactions),
        "isolated_nodes": num_isolates,
        "connected_components": num_connected_components,
        "nodes_csv_path": nodes_output_path,
        "edges_csv_path": edges_output_path,
        "graph_pt_path": graph_pt_output_path
    }

    return stats


if __name__ == "__main__":
    print("Executing UPI Graph Construction...")
    summary = construct_upi_graph()
    print("\n--- UPI GRAPH CONSTRUCTION COMPLETE ---")
    for k, v in summary.items():
        print(f"{k}: {v}")
