"""
Comprehensive Unit Test Suite for Hybrid GAT Model, Leakage Prevention, and Inference Pipeline.
"""

import os
import json
import numpy as np
import torch
import pytest

from src.models.gat_model import HybridGATModel
from src.models.model_utils import (
    set_seed,
    get_chronological_splits,
    compute_class_weights,
    evaluate_predictions,
    prepare_dataset_tensors
)
from src.models.train import get_causal_edge_index_dict
from src.models.predict import FraudPredictor


@pytest.fixture
def mock_graph_and_tensors():
    set_seed(42)
    node_input_dims = {
        "USER": 5,
        "MERCHANT": 3,
        "DEVICE": 3,
        "LOCATION": 3
    }
    x_dict = {
        "USER": torch.randn(10, 5),
        "MERCHANT": torch.randn(6, 3),
        "DEVICE": torch.randn(4, 3),
        "LOCATION": torch.randn(8, 3)
    }
    edge_index_dict = {
        ("USER", "TRANSACTED_WITH", "MERCHANT"): torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 0, 1]], dtype=torch.long),
        ("USER", "USED_DEVICE", "DEVICE"): torch.tensor([[0, 1, 2, 3, 4], [0, 1, 0, 1, 2]], dtype=torch.long),
        ("USER", "LOCATED_AT", "LOCATION"): torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], dtype=torch.long),
        ("MERCHANT", "REV_TRANSACTED_WITH", "USER"): torch.tensor([[0, 1, 2, 0, 1], [0, 1, 2, 3, 4]], dtype=torch.long),
        ("DEVICE", "REV_USED_DEVICE", "USER"): torch.tensor([[0, 1, 0, 1, 2], [0, 1, 2, 3, 4]], dtype=torch.long),
        ("LOCATION", "REV_LOCATED_AT", "USER"): torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]], dtype=torch.long),
    }
    txn_tabular = torch.randn(5, 75)
    txn_dyn = torch.randn(5, 16)
    entity_indices = torch.tensor([
        [0, 0, 0, 0],
        [1, 1, 1, 1],
        [2, 2, 0, 2],
        [3, 0, 1, 3],
        [4, 1, 2, 4]
    ], dtype=torch.long)
    labels = torch.tensor([0, 1, 0, 0, 1], dtype=torch.float32)

    return {
        "node_input_dims": node_input_dims,
        "x_dict": x_dict,
        "edge_index_dict": edge_index_dict,
        "txn_tabular": txn_tabular,
        "txn_dyn": txn_dyn,
        "entity_indices": entity_indices,
        "labels": labels
    }


def test_model_initialization_and_dims(mock_graph_and_tensors):
    """1 & 2: Test that model initializes and detects input dimensions correctly."""
    data = mock_graph_and_tensors
    model = HybridGATModel(
        node_input_dims=data["node_input_dims"],
        txn_tabular_dim=75,
        txn_dyn_graph_dim=16,
        gat_hidden_dim=32,
        gat_heads=2,
        gat_layers=2,
        entity_agg_dim=32,
        mlp_hidden_dims=[64, 32]
    )
    assert model is not None
    assert model.txn_tabular_dim == 75
    assert model.txn_dyn_graph_dim == 16
    assert model.gat_hidden_dim == 32


def test_forward_pass_and_output_shape(mock_graph_and_tensors):
    """3 & 4: Test forward pass and output shape for transaction-level prediction."""
    data = mock_graph_and_tensors
    model = HybridGATModel(
        node_input_dims=data["node_input_dims"],
        txn_tabular_dim=75,
        txn_dyn_graph_dim=16,
        gat_hidden_dim=32,
        gat_heads=2,
        gat_layers=2,
        entity_agg_dim=32,
        mlp_hidden_dims=[64, 32]
    )
    model.eval()

    with torch.no_grad():
        logits = model(
            x_dict=data["x_dict"],
            edge_index_dict=data["edge_index_dict"],
            txn_tabular_features=data["txn_tabular"],
            txn_dynamic_graph_features=data["txn_dyn"],
            entity_indices=data["entity_indices"]
        )

    # Output must be [B] (one logit per transaction event)
    assert logits.shape == (5,)
    assert not torch.isnan(logits).any()


def test_probability_range(mock_graph_and_tensors):
    """5: Test that fraud probability is strictly in [0, 1]."""
    data = mock_graph_and_tensors
    model = HybridGATModel(
        node_input_dims=data["node_input_dims"],
        txn_tabular_dim=75,
        txn_dyn_graph_dim=16
    )
    model.eval()

    with torch.no_grad():
        probs = model.predict_proba(
            x_dict=data["x_dict"],
            edge_index_dict=data["edge_index_dict"],
            txn_tabular_features=data["txn_tabular"],
            txn_dynamic_graph_features=data["txn_dyn"],
            entity_indices=data["entity_indices"]
        )

    assert probs.shape == (5,)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_chronological_split_properties():
    """7: Test that chronological train/val/test split is correct and non-overlapping."""
    num_samples = 1000
    train_idx, val_idx, test_idx = get_chronological_splits(num_samples, train_ratio=0.70, val_ratio=0.15)

    assert len(train_idx) == 700
    assert len(val_idx) == 150
    assert len(test_idx) == 150

    # Ensure strictly increasing order and no overlap
    assert train_idx[0] == 0 and train_idx[-1] == 699
    assert val_idx[0] == 700 and val_idx[-1] == 849
    assert test_idx[0] == 850 and test_idx[-1] == 999
    assert len(set(train_idx).intersection(set(val_idx))) == 0
    assert len(set(val_idx).intersection(set(test_idx))) == 0


def test_temporal_leakage_prevention(mock_graph_and_tensors):
    """8 & 9: Verify that no future edges are used when evaluating an earlier transaction batch."""
    data = mock_graph_and_tensors
    full_edges = data["edge_index_dict"]

    # For cutoff index 2, only edges 0 and 1 should exist in the causal graph
    causal_edges_2 = get_causal_edge_index_dict(full_edges, cutoff_txn_index=2)
    for rel, edge_idx in causal_edges_2.items():
        assert edge_idx.shape[1] == 2

    # For cutoff index 0 (initial cold-start event), edge indices must be empty
    causal_edges_0 = get_causal_edge_index_dict(full_edges, cutoff_txn_index=0)
    for rel, edge_idx in causal_edges_0.items():
        assert edge_idx.shape[1] == 0


def test_class_weights_training_only():
    """10: Verify class weights are calculated strictly from training labels."""
    train_labels = torch.tensor([0, 0, 0, 0, 1], dtype=torch.float32)  # 4 neg, 1 pos
    pos_weight = compute_class_weights(train_labels)
    assert pytest.approx(pos_weight.item(), 0.01) == 4.0


def test_evaluation_metrics_and_pr_auc():
    """11: Verify evaluation metrics calculation and PR-AUC."""
    y_true = np.array([0, 0, 1, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.85])
    metrics = evaluate_predictions(y_true, y_prob)

    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "fraud_class" in metrics
    assert metrics["accuracy"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_unknown_entity_is_rejected():
    """Reject unknown entities instead of silently mapping them to node index 0."""
    predictor = FraudPredictor.__new__(FraudPredictor)
    predictor.node_maps = {
        "USER": {"known_user": 0},
        "MERCHANT": {"known_merchant": 0},
        "DEVICE": {"known_device": 0},
        "LOCATION": {"known_location": 0},
    }
    predictor.device = torch.device("cpu")
    predictor.txn_dyn_graph_dim = 0
    predictor.feature_names = ["amount"]
    predictor.dyn_feature_names = []
    predictor.scaler = None
    predictor.dyn_scaler = None

    with pytest.raises(KeyError):
        predictor._resolve_entity_index("USER", "missing_user")


def test_saved_model_inference_pipeline():
    """12: Verify that saved model checkpoint can be loaded and used for prediction."""
    if os.path.exists("models/gat/gat_model.pt"):
        predictor = FraudPredictor(
            model_path="models/gat/gat_model.pt",
            graph_pt_path="data/graph/graph_data.pt"
        )
        sample_txn = {
            "user_id": "michelle89",
            "merchant_id": "8bdff36c-efba-4260-a801-8bd36f0f2eb0",
            "device_id": "0c51ef4f-41a8-41da-b721-b74a8055dc4c",
            "location": "(14.5837385, 85.305345)",
            "amount": 1960.754748,
            "log_amount": 7.581595,
            "transaction_time_of_day": 23.0,
            **{name: 0.0 for name in predictor.feature_names if name not in {"user_id", "merchant_id", "device_id", "location", "amount", "log_amount", "transaction_time_of_day"}}
        }
        prob = predictor.predict_transaction(sample_txn)
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0
