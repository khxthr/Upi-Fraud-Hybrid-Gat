"""
Training Pipeline for Hybrid GAT Model in UPI Fraud Detection.
Implements causal temporal edge masking, chronological data splits, training-only class imbalance
loss weighting, PR-AUC early stopping, full test-set evaluation, and artifact serialization.
"""

import os
import csv
import json
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from src.models.model_utils import (
    set_seed, compute_class_weights, FocalLoss,
    evaluate_predictions, plot_metrics, prepare_dataset_tensors
)
from src.models.gat_model import HybridGATModel


def get_causal_edge_index_dict(
    full_edge_index_dict: dict,
    cutoff_txn_index: int
) -> dict:
    """
    Constructs a causal temporal edge dictionary containing only edges created
    prior to the specified transaction index (strictly preventing future temporal leakage).

    Args:
        full_edge_index_dict: Dictionary mapping relation tuples to [2, N_total] edge indices.
        cutoff_txn_index: Maximum transaction index allowed (edges with index >= cutoff are excluded).

    Returns:
        Filtered edge_index_dict where each relation contains only edges with original index < cutoff.
    """
    causal_dict = {}
    for rel, edge_idx in full_edge_index_dict.items():
        if cutoff_txn_index <= 0:
            causal_dict[rel] = torch.empty((2, 0), dtype=torch.long, device=edge_idx.device)
        else:
            max_col = min(cutoff_txn_index, edge_idx.shape[1])
            causal_dict[rel] = edge_idx[:, :max_col]

    return causal_dict


def train_gat(config_path: str = "config.yaml") -> dict:
    """
    Executes the complete Hybrid GAT training, validation, and evaluation pipeline.

    Args:
        config_path: Path to YAML configuration file.

    Returns:
        Dictionary of final test evaluation metrics and training summary.
    """
    # 1. Load configuration
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {}

    training_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    split_cfg = cfg.get("split", {})
    output_cfg = cfg.get("outputs", {})
    data_cfg = cfg.get("data", {})

    seed = training_cfg.get("seed", 42)
    lr = training_cfg.get("learning_rate", 0.001)
    weight_decay = training_cfg.get("weight_decay", 1e-5)
    max_epochs = training_cfg.get("max_epochs", 100)
    patience = training_cfg.get("patience", 10)
    num_train_chunks = training_cfg.get("num_train_chunks", 5)
    loss_type = training_cfg.get("loss_type", "bce_weighted")

    gat_hidden_dim = model_cfg.get("gat_hidden_dim", 64)
    gat_heads = model_cfg.get("gat_heads", 4)
    gat_layers = model_cfg.get("gat_layers", 2)
    entity_agg_dim = model_cfg.get("entity_agg_dim", 64)
    mlp_hidden_dims = model_cfg.get("mlp_hidden_dims", [128, 64])
    dropout = model_cfg.get("dropout", 0.25)
    leaky_relu_slope = model_cfg.get("leaky_relu_slope", 0.2)

    graph_pt_path = data_cfg.get("graph_pt_path", "data/graph/graph_data.pt")
    model_save_path = output_cfg.get("model_file", "models/gat/gat_model.pt")
    metrics_save_path = output_cfg.get("metrics_file", "results/metrics/gat_metrics.json")
    history_save_path = output_cfg.get("history_file", "results/metrics/training_history.csv")
    plots_dir = output_cfg.get("plots_dir", "results/plots")

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}", flush=True)

    # 2. Prepare dataset tensors and chronological splits
    print("\n--- Loading Graph and Transaction Features ---", flush=True)
    data_tensors = prepare_dataset_tensors(
        graph_pt_path=graph_pt_path,
        train_ratio=split_cfg.get("train_ratio", 0.70),
        val_ratio=split_cfg.get("val_ratio", 0.15)
    )

    split_info = data_tensors["split_info"]
    print(f"Total Transactions: {split_info['num_total']}", flush=True)
    print(f"Train Set: {split_info['train_count']} txns | Fraud: {split_info['train_fraud_count']} ({split_info['train_fraud_pct']:.2f}%)", flush=True)
    print(f"Val Set:   {split_info['val_count']} txns | Fraud: {split_info['val_fraud_count']} ({split_info['val_fraud_pct']:.2f}%)", flush=True)
    print(f"Test Set:  {split_info['test_count']} txns | Fraud: {split_info['test_fraud_count']} ({split_info['test_fraud_pct']:.2f}%)", flush=True)

    # Save split information
    os.makedirs(os.path.dirname(metrics_save_path), exist_ok=True)
    with open(os.path.join(os.path.dirname(metrics_save_path) or ".", "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    x_dict = {k: v.to(device) for k, v in data_tensors["x_dict"].items()}
    full_edge_index_dict = {k: v.to(device) for k, v in data_tensors["edge_index_dict"].items()}
    txn_features = data_tensors["txn_features"].to(device)
    dyn_features = data_tensors["dyn_features"].to(device)
    labels = data_tensors["labels"].float().to(device)
    entity_indices = data_tensors["entity_indices"].to(device)

    train_idx = data_tensors["train_idx"]
    val_idx = data_tensors["val_idx"]
    test_idx = data_tensors["test_idx"]

    node_input_dims = {node_type: x.shape[1] for node_type, x in x_dict.items()}
    txn_tabular_dim = txn_features.shape[1]
    txn_dyn_graph_dim = dyn_features.shape[1]

    print(f"\nNode Input Dimensions: {node_input_dims}", flush=True)
    print(f"Transaction Tabular Features Dim: {txn_tabular_dim}", flush=True)
    print(f"Dynamic Graph Features Dim: {txn_dyn_graph_dim}", flush=True)

    # 3. Instantiate Hybrid GAT Model
    model = HybridGATModel(
        node_input_dims=node_input_dims,
        txn_tabular_dim=txn_tabular_dim,
        txn_dyn_graph_dim=txn_dyn_graph_dim,
        gat_hidden_dim=gat_hidden_dim,
        gat_heads=gat_heads,
        gat_layers=gat_layers,
        entity_agg_dim=entity_agg_dim,
        mlp_hidden_dims=mlp_hidden_dims,
        dropout=dropout,
        leaky_relu_slope=leaky_relu_slope
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Hybrid GAT Model Initialized with {total_params:,} trainable parameters.", flush=True)

    # 4. Configure Loss Function with Training-Only Class Weighting
    train_labels = labels[train_idx]
    pos_weight = compute_class_weights(train_labels).to(device)
    print(f"Computed Training Positive Class Weight: {pos_weight.item():.4f}", flush=True)

    if loss_type == "focal":
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
    else:
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # 5. Partition Training Set into Causal Temporal Chunks for Efficient Causal Snapshot Learning
    chunk_size = len(train_idx) // num_train_chunks
    train_chunks = []
    for c in range(num_train_chunks):
        c_start = c * chunk_size
        c_end = (c + 1) * chunk_size if c < num_train_chunks - 1 else len(train_idx)
        chunk_indices = train_idx[c_start:c_end]
        train_chunks.append((chunk_indices, chunk_indices[0]))  # (indices, cutoff_index)

    # Causal edges for validation: strictly edges before validation period (< val_idx[0])
    val_causal_edges = get_causal_edge_index_dict(full_edge_index_dict, cutoff_txn_index=val_idx[0])

    # Causal edges for test: strictly edges before test period (< test_idx[0])
    test_causal_edges = get_causal_edge_index_dict(full_edge_index_dict, cutoff_txn_index=test_idx[0])

    # 6. Training Loop with PR-AUC Early Stopping
    print("\n--- Starting Model Training ---", flush=True)
    best_val_pr_auc = -1.0
    best_epoch = 0
    patience_counter = 0
    history = []

    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_total = 0.0

        for chunk_indices, cutoff_index in train_chunks:
            optimizer.zero_grad()

            # Causal historical edge snapshot (strictly edges prior to this chunk's start)
            causal_edges = get_causal_edge_index_dict(full_edge_index_dict, cutoff_txn_index=cutoff_index)

            c_txn_feat = txn_features[chunk_indices]
            c_dyn_feat = dyn_features[chunk_indices]
            c_entity_idx = entity_indices[chunk_indices]
            c_labels = labels[chunk_indices]

            logits = model(
                x_dict=x_dict,
                edge_index_dict=causal_edges,
                txn_tabular_features=c_txn_feat,
                txn_dynamic_graph_features=c_dyn_feat,
                entity_indices=c_entity_idx
            )

            loss = criterion(logits, c_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            train_loss_total += loss.item() * len(chunk_indices)

        train_loss_avg = train_loss_total / len(train_idx)

        # Validation Phase: evaluate on validation transactions using causal pre-validation graph
        model.eval()
        with torch.no_grad():
            v_txn_feat = txn_features[val_idx]
            v_dyn_feat = dyn_features[val_idx]
            v_entity_idx = entity_indices[val_idx]
            v_labels = labels[val_idx]

            v_logits = model(
                x_dict=x_dict,
                edge_index_dict=val_causal_edges,
                txn_tabular_features=v_txn_feat,
                txn_dynamic_graph_features=v_dyn_feat,
                entity_indices=v_entity_idx
            )

            v_loss = criterion(v_logits, v_labels)
            val_loss = float(v_loss.item())

            val_probs = torch.sigmoid(v_logits).cpu().numpy()
            val_targets = v_labels.cpu().numpy()

        val_metrics = evaluate_predictions(val_targets, val_probs)

        val_pr_auc = val_metrics["pr_auc"]
        val_roc_auc = val_metrics["roc_auc"]
        val_f1 = val_metrics["f1_score"]
        val_recall = val_metrics["recall"]

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss_avg, 5),
            "val_loss": round(val_loss, 5),
            "val_pr_auc": round(val_pr_auc, 5),
            "val_roc_auc": round(val_roc_auc, 5),
            "val_f1": round(val_f1, 5),
            "val_recall": round(val_recall, 5)
        })

        if epoch % 5 == 0 or epoch == 1 or val_pr_auc > best_val_pr_auc:
            print(f"Epoch {epoch:03d}/{max_epochs:03d} | Train Loss: {train_loss_avg:.4f} | Val Loss: {val_loss:.4f} | Val PR-AUC: {val_pr_auc:.4f} | Val ROC-AUC: {val_roc_auc:.4f} | Val F1: {val_f1:.4f} | Val Recall: {val_recall:.4f}", flush=True)

        # Checkpoint based on primary validation metric (PR-AUC)
        if val_pr_auc > best_val_pr_auc:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            patience_counter = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "node_input_dims": node_input_dims,
                "txn_tabular_dim": txn_tabular_dim,
                "txn_dyn_graph_dim": txn_dyn_graph_dim,
                "gat_hidden_dim": gat_hidden_dim,
                "gat_heads": gat_heads,
                "gat_layers": gat_layers,
                "entity_agg_dim": entity_agg_dim,
                "mlp_hidden_dims": mlp_hidden_dims,
                "dropout": dropout,
                "leaky_relu_slope": leaky_relu_slope,
                "scaler": data_tensors["scaler"],
                "dyn_scaler": data_tensors["dyn_scaler"],
                "feature_names": data_tensors["feature_names"],
                "dyn_feature_names": data_tensors["dyn_feature_names"],
                "node_maps": data_tensors["node_maps"],
                "pos_weight": pos_weight.item(),
                "best_val_metrics": val_metrics
            }
            torch.save(checkpoint, model_save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n[Early Stopping Triggered] Validation PR-AUC did not improve for {patience} consecutive epochs.", flush=True)
                print(f"Restoring best checkpoint from Epoch {best_epoch} with Validation PR-AUC = {best_val_pr_auc:.4f}", flush=True)
                break

    # 7. Save Training History
    os.makedirs(os.path.dirname(history_save_path), exist_ok=True)
    with open(history_save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    # 8. Final Evaluation on the Untouched Test Set
    print("\n--- Evaluating Best Model Checkpoint on Untouched Test Set ---", flush=True)
    best_checkpoint = torch.load(model_save_path, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        t_txn_feat = txn_features[test_idx]
        t_dyn_feat = dyn_features[test_idx]
        t_entity_idx = entity_indices[test_idx]
        t_labels = labels[test_idx]

        t_logits = model(
            x_dict=x_dict,
            edge_index_dict=test_causal_edges,
            txn_tabular_features=t_txn_feat,
            txn_dynamic_graph_features=t_dyn_feat,
            entity_indices=t_entity_idx
        )

        test_probs = torch.sigmoid(t_logits).cpu().numpy()
        test_targets = t_labels.cpu().numpy()

    test_metrics = evaluate_predictions(test_targets, test_probs)

    # 9. Generate and Save Plots
    print("\n--- Generating Evaluation Curves and Confusion Matrix ---", flush=True)
    plot_paths = plot_metrics(test_targets, test_probs, plots_dir=plots_dir)

    # 10. Save Final Metrics JSON
    final_output = {
        "model_name": "HybridGAT",
        "best_epoch": best_epoch,
        "total_epochs_trained": len(history),
        "split_info": split_info,
        "test_metrics": test_metrics,
        "best_val_metrics": best_checkpoint["best_val_metrics"],
        "plot_paths": plot_paths,
        "model_checkpoint_path": model_save_path
    }

    os.makedirs(os.path.dirname(metrics_save_path), exist_ok=True)
    with open(metrics_save_path, "w") as f:
        json.dump(final_output, f, indent=2)

    print("\n========================================================", flush=True)
    print("           HYBRID GAT TEST SET EVALUATION RESULTS        ", flush=True)
    print("========================================================", flush=True)
    print(f"Accuracy:                {test_metrics['accuracy']:.4f}", flush=True)
    print(f"ROC-AUC:                 {test_metrics['roc_auc']:.4f}", flush=True)
    print(f"PR-AUC (Average Prec.):  {test_metrics['pr_auc']:.4f}", flush=True)
    print(f"Precision (Overall):     {test_metrics['precision']:.4f}", flush=True)
    print(f"Recall (Overall):        {test_metrics['recall']:.4f}", flush=True)
    print(f"F1-Score (Overall):      {test_metrics['f1_score']:.4f}", flush=True)
    print(f"\n--- Fraud Class (Target = 1) Metrics ---", flush=True)
    print(f"Fraud Precision:         {test_metrics['fraud_class']['precision']:.4f}", flush=True)
    print(f"Fraud Recall:            {test_metrics['fraud_class']['recall']:.4f}", flush=True)
    print(f"Fraud F1-Score:          {test_metrics['fraud_class']['f1']:.4f}", flush=True)
    print(f"\n--- Confusion Matrix ---", flush=True)
    print(f"TN: {test_metrics['confusion_matrix'][0][0]} | FP: {test_metrics['confusion_matrix'][0][1]}", flush=True)
    print(f"FN: {test_metrics['confusion_matrix'][1][0]} | TP: {test_metrics['confusion_matrix'][1][1]}", flush=True)
    print("========================================================\n", flush=True)

    return final_output


if __name__ == "__main__":
    train_gat()
