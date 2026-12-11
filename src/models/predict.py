"""
Prediction Interface Module for Hybrid GAT in UPI Fraud Detection.
Provides single-transaction and batch fraud probability inference using the trained GAT checkpoint.
"""

from typing import Dict, List, Any, Optional, Union
import os
import yaml
import numpy as np
import torch

from src.models.gat_model import HybridGATModel


class FraudPredictor:
    """
    Inference engine that loads the trained Hybrid GAT model checkpoint
    and produces calibrated fraud probabilities for transactions.
    """
    def __init__(
        self,
        model_path: str = "models/gat/gat_model.pt",
        graph_pt_path: str = "data/graph/graph_data.pt",
        device: Optional[str] = None
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained GAT model checkpoint not found at: {model_path}")

        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        # Load checkpoint
        self.checkpoint = torch.load(model_path, weights_only=False, map_location=self.device)

        self.node_input_dims = self.checkpoint["node_input_dims"]
        self.txn_tabular_dim = self.checkpoint["txn_tabular_dim"]
        self.txn_dyn_graph_dim = self.checkpoint["txn_dyn_graph_dim"]
        self.feature_names = self.checkpoint["feature_names"]
        self.dyn_feature_names = self.checkpoint.get("dyn_feature_names", [])
        self.scaler = self.checkpoint["scaler"]
        self.dyn_scaler = self.checkpoint.get("dyn_scaler", None)
        self.node_maps = self.checkpoint["node_maps"]

        # Initialize model architecture and load weights
        self.model = HybridGATModel(
            node_input_dims=self.node_input_dims,
            txn_tabular_dim=self.txn_tabular_dim,
            txn_dyn_graph_dim=self.txn_dyn_graph_dim,
            gat_hidden_dim=self.checkpoint.get("gat_hidden_dim", 64),
            gat_heads=self.checkpoint.get("gat_heads", 4),
            gat_layers=self.checkpoint.get("gat_layers", 2),
            entity_agg_dim=self.checkpoint.get("entity_agg_dim", 64),
            mlp_hidden_dims=self.checkpoint.get("mlp_hidden_dims", [128, 64]),
            dropout=self.checkpoint.get("dropout", 0.25),
            leaky_relu_slope=self.checkpoint.get("leaky_relu_slope", 0.2)
        ).to(self.device)

        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()

        # Load graph context (node features and topology)
        if os.path.exists(graph_pt_path):
            graph_payload = torch.load(graph_pt_path, weights_only=False, map_location=self.device)
            self.x_dict = {k: v.to(self.device) for k, v in graph_payload["x_dict"].items()}
            self.edge_index_dict = {k: v.to(self.device) for k, v in graph_payload["edge_index_dict"].items()}
        else:
            self.x_dict = None
            self.edge_index_dict = None

    def _resolve_entity_index(self, entity_type: str, entity_id: Any) -> int:
        """Resolve a raw entity ID to its mapped node index.

        Unknown entities are rejected explicitly instead of being silently mapped to
        node index 0, which would incorrectly create a hidden entity bucket and leak
        graph topology assumptions into inference.
        """
        try:
            return self.node_maps[entity_type][entity_id]
        except KeyError as exc:
            raise KeyError(f"Unknown {entity_type.lower()} entity ID: {entity_id!r}") from exc

    def predict_transaction(
        self,
        transaction: Dict[str, Any],
        dynamic_graph_features: Optional[Dict[str, float]] = None,
        custom_edge_index_dict: Optional[Dict] = None
    ) -> float:
        """
        Computes fraud probability for a single transaction.

        Args:
            transaction: Dictionary containing transaction features and entity identifiers
                         (user_id, merchant_id, device_id, location, and predictive features).
            dynamic_graph_features: Optional dictionary of dynamic graph metrics.
            custom_edge_index_dict: Optional causal historical edge dictionary.

        Returns:
            Float fraud probability in range [0.0, 1.0].
        """
        # 1. Map entity IDs to zero-indexed node indices
        u_id = transaction.get("user_id", "")
        m_id = transaction.get("merchant_id", "")
        d_id = transaction.get("device_id", "")
        l_id = transaction.get("location", "")

        u_idx = self._resolve_entity_index("USER", u_id)
        m_idx = self._resolve_entity_index("MERCHANT", m_id)
        d_idx = self._resolve_entity_index("DEVICE", d_id)
        l_idx = self._resolve_entity_index("LOCATION", l_id)

        entity_idx = torch.tensor([[u_idx, m_idx, d_idx, l_idx]], dtype=torch.long, device=self.device)

        # 2. Extract and scale tabular features
        raw_feat_vector = [float(transaction.get(f, 0.0)) for f in self.feature_names]
        scaled_feat = self.scaler.transform([raw_feat_vector])
        txn_feat_tensor = torch.tensor(scaled_feat, dtype=torch.float32, device=self.device)

        # 3. Extract and scale dynamic graph features
        if self.txn_dyn_graph_dim > 0:
            if dynamic_graph_features is not None:
                raw_dyn_vector = [float(dynamic_graph_features.get(f, 0.0)) for f in self.dyn_feature_names]
            else:
                raw_dyn_vector = [float(transaction.get(f, 0.0)) for f in self.dyn_feature_names]

            if self.dyn_scaler is not None:
                scaled_dyn = self.dyn_scaler.transform([raw_dyn_vector])
            else:
                scaled_dyn = [raw_dyn_vector]
            dyn_feat_tensor = torch.tensor(scaled_dyn, dtype=torch.float32, device=self.device)
        else:
            dyn_feat_tensor = torch.empty((1, 0), dtype=torch.float32, device=self.device)

        # 4. Use provided or default edge indices
        edge_dict = custom_edge_index_dict if custom_edge_index_dict is not None else self.edge_index_dict

        # 5. Forward Pass
        with torch.no_grad():
            prob = self.model.predict_proba(
                x_dict=self.x_dict,
                edge_index_dict=edge_dict,
                txn_tabular_features=txn_feat_tensor,
                txn_dynamic_graph_features=dyn_feat_tensor,
                entity_indices=entity_idx
            )

        return float(prob.item())

    def predict_batch(
        self,
        txn_features_matrix: torch.Tensor,
        dyn_features_matrix: torch.Tensor,
        entity_indices: torch.Tensor,
        edge_index_dict: Optional[Dict] = None
    ) -> np.ndarray:
        """
        Executes batch fraud probability inference.

        Args:
            txn_features_matrix: Tensor[B, D_tabular]
            dyn_features_matrix: Tensor[B, D_dyn]
            entity_indices: Tensor[B, 4]
            edge_index_dict: Optional active edge dictionary

        Returns:
            Numpy array of shape [B] containing fraud probabilities.
        """
        edge_dict = edge_index_dict if edge_index_dict is not None else self.edge_index_dict

        with torch.no_grad():
            probs = self.model.predict_proba(
                x_dict=self.x_dict,
                edge_index_dict=edge_dict,
                txn_tabular_features=txn_features_matrix.to(self.device),
                txn_dynamic_graph_features=dyn_features_matrix.to(self.device),
                entity_indices=entity_indices.to(self.device)
            )

        return probs.cpu().numpy()
