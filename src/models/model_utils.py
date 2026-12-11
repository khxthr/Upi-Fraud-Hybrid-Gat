"""
Model Utilities Module for UPI Fraud Detection.
Provides dataset loading, leakage-free chronological splitting, class weighting,
standardization, loss functions, comprehensive metric computation, and publication-ready plotting.
"""

import os
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from sklearn.preprocessing import StandardScaler


def set_seed(seed: int = 42) -> None:
    """Sets random seeds across all libraries for deterministic reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_chronological_splits(
    num_samples: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates strict chronological index slices for Train, Validation, and Test sets.

    Args:
        num_samples: Total number of transactions.
        train_ratio: Fraction of earliest transactions for training (default 0.70).
        val_ratio: Fraction of subsequent transactions for validation (default 0.15).

    Returns:
        Tuple of (train_indices, val_indices, test_indices) as numpy arrays.
    """
    n_train = int(train_ratio * num_samples)
    n_val = int(val_ratio * num_samples)

    train_indices = np.arange(0, n_train)
    val_indices = np.arange(n_train, n_train + n_val)
    test_indices = np.arange(n_train + n_val, num_samples)

    return train_indices, val_indices, test_indices


def compute_class_weights(train_labels: torch.Tensor) -> torch.Tensor:
    """
    Computes positive class weight for BCEWithLogitsLoss strictly using training labels.

    Args:
        train_labels: 1D Tensor of binary training labels (0 or 1).

    Returns:
        1D Tensor containing pos_weight = (num_negatives / num_positives).
    """
    num_pos = torch.sum(train_labels == 1).item()
    num_neg = torch.sum(train_labels == 0).item()

    if num_pos == 0:
        return torch.tensor([1.0], dtype=torch.float32)

    pos_weight = float(num_neg) / float(num_pos)
    return torch.tensor([pos_weight], dtype=torch.float32)


class FocalLoss(nn.Module):
    """
    Binary Focal Loss for addressing severe class imbalance by down-weighting easy examples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(inputs)
        targets = targets.float()
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        loss = alpha_t * ((1.0 - p_t) ** self.gamma) * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5
) -> dict:
    """
    Computes comprehensive binary classification metrics for fraud detection.

    Args:
        y_true: Array of ground-truth binary labels (0 or 1).
        y_prob: Array of predicted fraud probabilities in [0, 1].
        threshold: Decision threshold for binary classification.

    Returns:
        Dictionary of all required evaluation metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        roc_auc = 0.0

    try:
        pr_auc = float(average_precision_score(y_true, y_prob))
    except Exception:
        pr_auc = 0.0

    cm = confusion_matrix(y_true, y_pred).tolist()

    # Per-class precision, recall, f1
    # Class 0: Legitimate, Class 1: Fraud
    prec_per_class = precision_score(y_true, y_pred, average=None, zero_division=0).tolist()
    rec_per_class = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "threshold": threshold,
        "fraud_class": {
            "precision": prec_per_class[1] if len(prec_per_class) > 1 else prec,
            "recall": rec_per_class[1] if len(rec_per_class) > 1 else rec,
            "f1": f1_per_class[1] if len(f1_per_class) > 1 else f1
        },
        "legit_class": {
            "precision": prec_per_class[0] if len(prec_per_class) > 0 else 0.0,
            "recall": rec_per_class[0] if len(rec_per_class) > 0 else 0.0,
            "f1": f1_per_class[0] if len(f1_per_class) > 0 else 0.0
        }
    }


def plot_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    plots_dir: str = "results/plots",
    threshold: float = 0.5
) -> dict:
    """
    Generates and saves publication-quality evaluation plots:
    1. Confusion Matrix
    2. ROC Curve
    3. Precision-Recall Curve

    Args:
        y_true: Ground truth binary labels.
        y_prob: Predicted probabilities.
        plots_dir: Destination directory.
        threshold: Decision threshold.

    Returns:
        Dictionary of saved plot file paths.
    """
    os.makedirs(plots_dir, exist_ok=True)
    y_pred = (y_prob >= threshold).astype(int)

    # 1. Confusion Matrix Plot
    cm = confusion_matrix(y_true, y_pred)
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    plt.figure(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate (0)", "Fraud (1)"],
        yticklabels=["Legitimate (0)", "Fraud (1)"],
        cbar=True
    )
    plt.title("UPI Fraud Detection - Confusion Matrix (Test Set)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=10)
    plt.ylabel("Actual Label", fontsize=10)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()

    # 2. ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    roc_path = os.path.join(plots_dir, "roc_curve.png")
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Hybrid GAT (ROC-AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="grey", lw=1.5, linestyle="--", label="Random Classifier (AUC = 0.50)")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=10)
    plt.ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=10)
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(roc_path, dpi=300)
    plt.close()

    # 3. Precision-Recall Curve Plot
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    base_rate = np.sum(y_true) / len(y_true)
    pr_path = os.path.join(plots_dir, "precision_recall_curve.png")
    plt.figure(figsize=(7, 5), dpi=300)
    plt.plot(recall, precision, color="#d62728", lw=2.5, label=f"Hybrid GAT (PR-AUC = {pr_auc:.4f})")
    plt.axhline(y=base_rate, color="grey", lw=1.5, linestyle="--", label=f"Baseline Prevalence ({base_rate*100:.1f}%)")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("Recall (True Positive Rate)", fontsize=10)
    plt.ylabel("Precision (Positive Predictive Value)", fontsize=10)
    plt.title("Precision-Recall (PR) Curve - UPI Fraud Detection", fontsize=12, fontweight="bold", pad=12)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(pr_path, dpi=300)
    plt.close()

    return {
        "confusion_matrix_plot": cm_path,
        "roc_curve_plot": roc_path,
        "pr_curve_plot": pr_path
    }


def prepare_dataset_tensors(
    graph_pt_path: str = "data/graph/graph_data.pt",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15
) -> dict:
    """
    Loads graph data and feature matrices, extracts entity mapping indices for each transaction,
    performs chronological splitting, and standardizes continuous features strictly on train set.

    Args:
        graph_pt_path: Path to serialized graph_data.pt.
        train_ratio: Chronological train split fraction.
        val_ratio: Chronological validation split fraction.

    Returns:
        Dictionary containing all preprocessed tensors, scaler, entity indices, and split metadata.
    """
    if not os.path.exists(graph_pt_path):
        raise FileNotFoundError(f"Graph data artifact not found at: {graph_pt_path}")

    payload = torch.load(graph_pt_path, weights_only=False)

    x_dict = payload["x_dict"]
    edge_index_dict = payload["edge_index_dict"]
    edge_attr_dict = payload.get("edge_attr_dict", {})
    txn_features = payload["transaction_features"]  # [N, 75]
    txn_labels = payload["transaction_labels"]      # [N]
    txn_ids = payload["transaction_ids"]
    feature_names = payload["feature_names"]
    node_maps = payload["node_maps"]
    dyn_feats_raw = payload.get("dynamic_graph_features", [])

    num_samples = txn_features.shape[0]

    # Extract dynamic graph features into a 2D tensor [N, 16]
    dyn_keys = [
        "user_graph_degree", "merchant_graph_in_degree", "device_graph_degree", "location_graph_degree",
        "shared_device_user_count", "merchant_connected_users_count", "location_connected_users_count",
        "user_connected_merchants_count", "user_connected_devices_count", "user_connected_locations_count",
        "user_merchant_past_transacted_count", "user_device_past_used_count", "user_location_past_visited_count",
        "user_recent_graph_activity_30m", "merchant_recent_graph_activity_30m", "device_recent_graph_activity_30m", "location_recent_graph_activity_30m"
    ]
    # Filter available keys dynamically
    if len(dyn_feats_raw) > 0:
        sample_keys = dyn_feats_raw[0].keys()
        active_dyn_keys = [k for k in dyn_keys if k in sample_keys]
        dyn_matrix = [
            [float(r.get(k, 0.0)) for k in active_dyn_keys]
            for r in dyn_feats_raw
        ]
        dyn_tensor = torch.tensor(dyn_matrix, dtype=torch.float32)
    else:
        active_dyn_keys = []
        dyn_tensor = torch.empty((num_samples, 0), dtype=torch.float32)

    # Extract per-transaction entity node indices: (USER, MERCHANT, DEVICE, LOCATION)
    u_edges = edge_index_dict[("USER", "TRANSACTED_WITH", "MERCHANT")]
    d_edges = edge_index_dict[("USER", "USED_DEVICE", "DEVICE")]
    l_edges = edge_index_dict[("USER", "LOCATED_AT", "LOCATION")]

    user_indices = u_edges[0]      # [N]
    merchant_indices = u_edges[1]  # [N]
    device_indices = d_edges[1]    # [N]
    location_indices = l_edges[1]  # [N]

    entity_indices = torch.stack([user_indices, merchant_indices, device_indices, location_indices], dim=1)  # [N, 4]

    # Chronological Split
    train_idx, val_idx, test_idx = get_chronological_splits(num_samples, train_ratio, val_ratio)

    # Scale continuous tabular features using ONLY training split statistics (Leakage Prevention)
    scaler = StandardScaler()
    txn_features_np = txn_features.cpu().numpy()

    scaler.fit(txn_features_np[train_idx])
    txn_features_scaled = torch.tensor(scaler.transform(txn_features_np), dtype=torch.float32)

    # Scale dynamic graph features similarly on train split
    dyn_scaler = StandardScaler()
    dyn_np = dyn_tensor.cpu().numpy()
    if dyn_np.shape[1] > 0:
        dyn_scaler.fit(dyn_np[train_idx])
        dyn_scaled = torch.tensor(dyn_scaler.transform(dyn_np), dtype=torch.float32)
    else:
        dyn_scaled = dyn_tensor

    # Split summary
    train_labels = txn_labels[train_idx]
    val_labels = txn_labels[val_idx]
    test_labels = txn_labels[test_idx]

    split_info = {
        "num_total": num_samples,
        "train_count": len(train_idx),
        "val_count": len(val_idx),
        "test_count": len(test_idx),
        "train_fraud_count": int(torch.sum(train_labels == 1).item()),
        "train_fraud_pct": float(torch.sum(train_labels == 1).item() / len(train_idx) * 100),
        "val_fraud_count": int(torch.sum(val_labels == 1).item()),
        "val_fraud_pct": float(torch.sum(val_labels == 1).item() / len(val_idx) * 100),
        "test_fraud_count": int(torch.sum(test_labels == 1).item()),
        "test_fraud_pct": float(torch.sum(test_labels == 1).item() / len(test_idx) * 100)
    }

    return {
        "x_dict": x_dict,
        "edge_index_dict": edge_index_dict,
        "edge_attr_dict": edge_attr_dict,
        "txn_features": txn_features_scaled,
        "txn_features_unscaled": txn_features,
        "dyn_features": dyn_scaled,
        "dyn_features_unscaled": dyn_tensor,
        "labels": txn_labels,
        "txn_ids": txn_ids,
        "entity_indices": entity_indices,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "scaler": scaler,
        "dyn_scaler": dyn_scaler,
        "feature_names": feature_names,
        "dyn_feature_names": active_dyn_keys,
        "node_maps": node_maps,
        "split_info": split_info
    }
