"""
Hybrid Graph Attention Network (GAT) Model for UPI Fraud Detection.
Combines heterogeneous graph node representations (USER, MERCHANT, DEVICE, LOCATION)
with tabular transaction/temporal/behavioral engineered features and dynamic graph features
into a unified transaction-level classification architecture.
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATv2Conv


class HeteroGATBlock(nn.Module):
    """
    A single Heterogeneous Graph Attention block supporting all multi-relational
    UPI payment edges with residual connections and layer normalization.
    """
    def __init__(
        self,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.2,
        leaky_relu_slope: float = 0.2
    ):
        super(HeteroGATBlock, self).__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.dropout = dropout
        self.leaky_relu_slope = leaky_relu_slope

        # Define multi-relational heterogeneous attention convolutions
        self.conv = HeteroConv({
            ("USER", "TRANSACTED_WITH", "MERCHANT"): GATv2Conv(
                (hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False
            ),
            ("USER", "USED_DEVICE", "DEVICE"): GATv2Conv(
                (hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False
            ),
            ("USER", "LOCATED_AT", "LOCATION"): GATv2Conv(
                (hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False
            ),
            ("MERCHANT", "REV_TRANSACTED_WITH", "USER"): GATv2Conv(
                (hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False
            ),
            ("DEVICE", "REV_USED_DEVICE", "USER"): GATv2Conv(
                (hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False
            ),
            ("LOCATION", "REV_LOCATED_AT", "USER"): GATv2Conv(
                (hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False
            ),
        }, aggr="sum")

        self.norms = nn.ModuleDict({
            "USER": nn.LayerNorm(hidden_dim),
            "MERCHANT": nn.LayerNorm(hidden_dim),
            "DEVICE": nn.LayerNorm(hidden_dim),
            "LOCATION": nn.LayerNorm(hidden_dim),
        })

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        out_dict = self.conv(x_dict, edge_index_dict)
        res_dict = {}

        for node_type, h_orig in x_dict.items():
            if node_type in out_dict and out_dict[node_type] is not None:
                h_new = out_dict[node_type]
                h_combined = self.norms[node_type](h_new + h_orig)
            else:
                h_combined = self.norms[node_type](h_orig)

            h_act = F.leaky_relu(h_combined, negative_slope=self.leaky_relu_slope)
            res_dict[node_type] = F.dropout(h_act, p=self.dropout, training=self.training)

        return res_dict


class HybridGATModel(nn.Module):
    """
    Hybrid GAT Model for transaction-level fraud probability prediction.
    Fuses:
      1. Heterogeneous GAT node embeddings (USER, MERCHANT, DEVICE, LOCATION)
      2. High-dimensional transaction, temporal, and behavioral feature vectors
      3. Dynamic, leakage-safe graph structural features
    """
    def __init__(
        self,
        node_input_dims: Dict[str, int],
        txn_tabular_dim: int,
        txn_dyn_graph_dim: int,
        gat_hidden_dim: int = 64,
        gat_heads: int = 4,
        gat_layers: int = 2,
        entity_agg_dim: int = 64,
        mlp_hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.25,
        leaky_relu_slope: float = 0.2
    ):
        super(HybridGATModel, self).__init__()

        if mlp_hidden_dims is None:
            mlp_hidden_dims = [128, 64]

        self.node_input_dims = node_input_dims
        self.txn_tabular_dim = txn_tabular_dim
        self.txn_dyn_graph_dim = txn_dyn_graph_dim
        self.gat_hidden_dim = gat_hidden_dim
        self.entity_agg_dim = entity_agg_dim
        self.leaky_relu_slope = leaky_relu_slope

        # 1. Initial Node Linear Encoders (project raw node features to GAT hidden dim)
        self.node_encoders = nn.ModuleDict({
            node_type: nn.Sequential(
                nn.Linear(in_dim, gat_hidden_dim),
                nn.LayerNorm(gat_hidden_dim),
                nn.LeakyReLU(negative_slope=leaky_relu_slope)
            )
            for node_type, in_dim in node_input_dims.items()
        })

        # 2. Heterogeneous GAT Layers
        self.gat_layers = nn.ModuleList([
            HeteroGATBlock(
                hidden_dim=gat_hidden_dim,
                heads=gat_heads,
                dropout=dropout,
                leaky_relu_slope=leaky_relu_slope
            )
            for _ in range(gat_layers)
        ])

        # 3. Transaction Entity Aggregation Layer (combines User, Merchant, Device, Location)
        # Input dim: 4 * gat_hidden_dim -> entity_agg_dim
        self.entity_aggregator = nn.Sequential(
            nn.Linear(4 * gat_hidden_dim, entity_agg_dim),
            nn.LayerNorm(entity_agg_dim),
            nn.LeakyReLU(negative_slope=leaky_relu_slope),
            nn.Dropout(dropout)
        )

        # 4. Multi-Layer Perceptron (MLP) Classification Head
        # Total fusion input dim: tabular features + dynamic graph features + aggregated entity embedding
        fusion_in_dim = txn_tabular_dim + txn_dyn_graph_dim + entity_agg_dim

        layers = []
        prev_dim = fusion_in_dim
        for hidden_dim in mlp_hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.LeakyReLU(negative_slope=leaky_relu_slope))
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.classifier = nn.Sequential(*layers)

    def encode_nodes(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Runs node feature projection and GAT message passing over active edge indices.

        Args:
            x_dict: Dict of raw node features per node type.
            edge_index_dict: Dict of active (causal/historical) edge indices.

        Returns:
            Dict of final node embeddings per node type.
        """
        # Initial projection
        h_dict = {
            node_type: self.node_encoders[node_type](x)
            for node_type, x in x_dict.items()
        }

        # Sequential GAT layers
        for layer in self.gat_layers:
            h_dict = layer(h_dict, edge_index_dict)

        return h_dict

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        txn_tabular_features: torch.Tensor,
        txn_dynamic_graph_features: torch.Tensor,
        entity_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Executes end-to-end forward pass producing transaction-level fraud logits.

        Args:
            x_dict: Node feature dictionary {node_type: Tensor[N_type, D_type]}.
            edge_index_dict: Edge dictionary {(src, rel, dst): Tensor[2, E_rel]}.
            txn_tabular_features: Tensor[B, D_tabular] of scaled transaction features.
            txn_dynamic_graph_features: Tensor[B, D_dyn] of dynamic graph features.
            entity_indices: Tensor[B, 4] with columns [user_idx, merchant_idx, device_idx, location_idx].

        Returns:
            Tensor[B] of unbounded raw fraud logits.
        """
        # 1. Compute node embeddings via GAT
        node_embeddings = self.encode_nodes(x_dict, edge_index_dict)

        # 2. Extract transaction-specific entity embeddings
        user_idx = entity_indices[:, 0]
        merch_idx = entity_indices[:, 1]
        device_idx = entity_indices[:, 2]
        loc_idx = entity_indices[:, 3]

        h_u = node_embeddings["USER"][user_idx]          # [B, H]
        h_m = node_embeddings["MERCHANT"][merch_idx]      # [B, H]
        h_d = node_embeddings["DEVICE"][device_idx]        # [B, H]
        h_l = node_embeddings["LOCATION"][loc_idx]        # [B, H]

        # 3. Concatenate and project entity representations
        h_entities = torch.cat([h_u, h_m, h_d, h_l], dim=-1)  # [B, 4H]
        h_entity_rep = self.entity_aggregator(h_entities)      # [B, entity_agg_dim]

        # 4. Multi-modal hybrid fusion
        fusion_components = []
        if txn_tabular_features is not None and txn_tabular_features.shape[1] > 0:
            fusion_components.append(txn_tabular_features)
        if txn_dynamic_graph_features is not None and txn_dynamic_graph_features.shape[1] > 0:
            fusion_components.append(txn_dynamic_graph_features)
        fusion_components.append(h_entity_rep)

        fused_vector = torch.cat(fusion_components, dim=-1)    # [B, D_total]

        # 5. MLP Classification Head
        logits = self.classifier(fused_vector).squeeze(-1)    # [B]
        return logits

    def predict_proba(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        txn_tabular_features: torch.Tensor,
        txn_dynamic_graph_features: torch.Tensor,
        entity_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Returns calibrated fraud probabilities in [0, 1] using sigmoid activation.
        """
        logits = self.forward(
            x_dict, edge_index_dict, txn_tabular_features, txn_dynamic_graph_features, entity_indices
        )
        return torch.sigmoid(logits)
