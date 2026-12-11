"""
Interactive Demo Engine for UPI Fraud Detection.
Integrates:
  1. Causal Hybrid GAT model checkpoint with dynamic cold-start node injection
  2. Validation-fitted Platt calibration (sigma(a * z + b))
  3. Multi-dimensional RiskEngine using actual configured weights and decision thresholds
  4. Comprehensive explainability with explicit cold-start status and graph context notices
  5. Realistic background feature imputation for arbitrary custom inputs
"""

import os
import sys
import time
import math
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.gat_model import HybridGATModel
from src.risk_engine.decision_engine import RiskEngine
from src.explainability.explanation_generator import ExplanationGenerator
from src.graph.node_builder import get_cold_start_vector
from src.graph.graph_features import OnlineDynamicGraphTracker, parse_global_timestamp
from src.graph.session_node_registry import SessionNodeRegistry, EntityLifecycleState

# Default validation-fitted Platt calibration parameters for the corrected causal model
# Learned on validation split: sigma(3.6003 * z - 1.9039)
DEFAULT_PLATT_SLOPE = 3.6003
DEFAULT_PLATT_INTERCEPT = -1.9039

# Established entities from dataset for baseline reference
REFERENCE_ESTABLISHED_USER = "owilliams"
REFERENCE_ESTABLISHED_MERCHANT = "da2aec1a-42d5-4b13-bbe7-3a5ce249005b"
REFERENCE_ESTABLISHED_DEVICE = "3bc5984c-bcea-42fb-a66f-0a32e62fd5a1"
REFERENCE_ESTABLISHED_LOCATION = "(88.037337, 148.967632)"


class DemoEngine:
    """
    Interactive inference engine for evaluating UPI transactions under both established
    and unseen/cold-start entity conditions.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        graph_pt_path: Optional[str] = None,
        config_path: Optional[str] = None,
        data_path: Optional[str] = None,
        platt_slope: float = DEFAULT_PLATT_SLOPE,
        platt_intercept: float = DEFAULT_PLATT_INTERCEPT,
        device: Optional[str] = None
    ):
        self.config_path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
        self._load_config()

        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        # Resolve primary model checkpoint (prioritize explicitly passed model_path, fallback to corrected causal model, fallback to baseline)
        if model_path:
            self.model_path = Path(model_path)
        else:
            deployed_path = PROJECT_ROOT / "models/deployed/hybrid_gat_frozen_43_bundle.pt"
            baseline_path = PROJECT_ROOT / "models/gat/gat_model.pt"
            self.model_path = deployed_path if deployed_path.exists() else baseline_path

        # Resolve graph payload path
        if graph_pt_path:
            self.graph_pt_path = Path(graph_pt_path)
        else:
            self.graph_pt_path = PROJECT_ROOT / "data/graph/graph_data.pt"

        self.data_path = Path(data_path) if data_path else PROJECT_ROOT / "data/processed/transaction_features.csv"
        self.platt_slope = platt_slope
        self.platt_intercept = platt_intercept

        # Initialize core components
        self._init_model_and_graph()
        self._init_dynamic_graph_tracker()
        self._init_session_registry()
        self._load_genuine_baseline_template()

        self.risk_engine = RiskEngine(config_path=str(self.config_path))
        self.explanation_generator = ExplanationGenerator(
            risk_engine=self.risk_engine,
            config_path=str(self.config_path)
        )

    def _load_config(self) -> None:
        """Loads configuration settings from YAML."""
        if self.config_path.exists():
            with open(self.config_path, "r") as f:
                self.config = yaml.safe_load(f) or {}
        else:
            self.config = {}

        risk_cfg = self.config.get("risk_engine", {})
        self.weights = risk_cfg.get("weights", {
            "model_risk": 0.50,
            "transaction_risk": 0.15,
            "behavioral_risk": 0.15,
            "graph_risk": 0.15,
            "device_location_risk": 0.05
        })
        thresholds = risk_cfg.get("thresholds", {})
        self.low_max = float(thresholds.get("low_max", 39.0))
        self.medium_max = float(thresholds.get("medium_max", 69.0))
        self.high_min = float(thresholds.get("high_min", 70.0))

    def _init_model_and_graph(self) -> None:
        """Loads model weights, scalers, entity node maps, and graph context."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found at: {self.model_path}")

        self.checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)

        self.node_input_dims = self.checkpoint["node_input_dims"]
        self.txn_tabular_dim = self.checkpoint["txn_tabular_dim"]
        self.txn_dyn_graph_dim = self.checkpoint.get("txn_dyn_graph_dim", 0)
        self.feature_names = self.checkpoint["feature_names"]
        self.dyn_feature_names = self.checkpoint.get("dyn_feature_names", [])
        self.scaler = self.checkpoint["scaler"]
        self.dyn_scaler = self.checkpoint.get("dyn_scaler", None)
        self.node_maps = self.checkpoint["node_maps"]

        if "platt_slope" in self.checkpoint:
            self.platt_slope = float(self.checkpoint["platt_slope"])
        if "platt_intercept" in self.checkpoint:
            self.platt_intercept = float(self.checkpoint["platt_intercept"])

        # Instantiate HybridGATModel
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

        # Load graph topology
        if self.graph_pt_path.exists():
            graph_payload = torch.load(self.graph_pt_path, map_location=self.device, weights_only=False)
            if "test_x_dict" in graph_payload:
                self.x_dict = {k: v.to(self.device) for k, v in graph_payload["test_x_dict"].items()}
            elif "x_dict" in graph_payload:
                self.x_dict = {k: v.to(self.device) for k, v in graph_payload["x_dict"].items()}
            else:
                self.x_dict = {}

            if "edge_index_dict" in graph_payload:
                self.edge_index_dict = {k: v.to(self.device) for k, v in graph_payload["edge_index_dict"].items()}
            else:
                self.edge_index_dict = {}
        else:
            self.x_dict = {}
            self.edge_index_dict = {}

        # Precompute static node embeddings to optimize CPU inference latency
        if self.x_dict and self.edge_index_dict:
            with torch.no_grad():
                self.static_node_embeddings = self.model.encode_nodes(self.x_dict, self.edge_index_dict)
        else:
            self.static_node_embeddings = None

    def _init_dynamic_graph_tracker(self) -> None:
        """Initializes online dynamic graph tracker from historical transactions up to validation cutoff."""
        self.graph_tracker = OnlineDynamicGraphTracker(recent_activity_window_seconds=1800.0)
        historical_path = self.data_path if self.data_path.exists() else PROJECT_ROOT / "data/processed/transactions_clean.csv"
        if historical_path.exists():
            try:
                import csv
                with open(historical_path, mode="r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    txns = list(reader)
                cutoff = min(22433, len(txns))
                self.graph_tracker.initialize_from_transactions(txns, cutoff_index=cutoff)
            except Exception:
                self.graph_tracker.reset()

    def _init_session_registry(self) -> None:
        """Initializes session node registry with static node mappings from pre-trained graph."""
        self.session_registry = SessionNodeRegistry(
            static_node_maps=self.node_maps,
            warming_threshold=3,
            session_id="demo_session"
        )

    def reset_session(self) -> None:
        """Deterministically resets session registry and dynamic graph tracker to pristine initial baseline."""
        self.session_registry.reset()
        self.graph_tracker.reset()
        self._init_dynamic_graph_tracker()

    def _load_genuine_baseline_template(self) -> None:
        """Loads median genuine features from processed data and sanitizes anomalous defaults."""
        if self.data_path.exists():
            try:
                df = pd.read_csv(self.data_path)
                gen_df = df[df.get("is_fraud", 0) == 0]
                if len(gen_df) > 0:
                    self.baseline_template = gen_df.median(numeric_only=True).to_dict()
                else:
                    self.baseline_template = {}
            except Exception:
                self.baseline_template = {}
        else:
            self.baseline_template = {}

        # Preprocessing sanity: neutralize synthetic anomalies in baseline defaults
        # 1. Geographic discrepancy: default to 0.0 km (no geographic anomaly for routine payments)
        self.baseline_template["geographic_disparity"] = 0.0
        self.baseline_template["geographic_location_vs_ip"] = 0.0
        # 2. Link click latency: -1.0 sentinel denotes no external link click (prevents rapid-click rule trigger)
        self.baseline_template["time_between_link_click_and_transaction"] = -1.0
        self.baseline_template["session_source_link"] = 0.0
        self.baseline_template["has_url_referrer"] = 0.0
        # 3. Behavioral and security indicators default to neutral genuine state
        self.baseline_template["time_since_last_transaction"] = 3600.0
        self.baseline_template["rapid_transaction_flag"] = 0.0
        self.baseline_template["is_night_transaction"] = 0.0
        self.baseline_template["is_new_device_for_user"] = 0.0
        self.baseline_template["is_new_location_for_user"] = 0.0
        self.baseline_template["is_new_merchant_for_user"] = 0.0
        self.baseline_template["unusual_device_flag"] = 0.0
        self.baseline_template["unusual_ip_flag"] = 0.0
        self.baseline_template["unusual_location_flag"] = 0.0
        self.baseline_template["screen_mirroring_installed"] = 0.0
        self.baseline_template["screen_sharing_detected"] = 0.0
        self.baseline_template["critical_permissions_granted"] = 0.0
        self.baseline_template["pin_entry_pasted"] = 0.0
        self.baseline_template["has_urgent_keywords"] = 0.0
        self.baseline_template["input_timing_consistency"] = 1.0
        self.baseline_template["input_pause_patterns"] = 0.0
        self.baseline_template["app_switching_frequency"] = 0.0
        self.baseline_template["authentication_attempts"] = 1.0
        self.baseline_template["failed_transaction_count"] = 0.0
        self.baseline_template["is_collection_request"] = 0.0
        self.baseline_template["transaction_velocity"] = 1.0

    def resolve_entity_index(
        self,
        entity_type: str,
        entity_id: Any,
        active_x_dict: Dict[str, torch.Tensor]
    ) -> Tuple[int, Dict[str, torch.Tensor], bool]:
        """
        Resolves entity ID to node index and cold-start status via SessionNodeRegistry.
        Returns: (node_idx, active_x_dict, is_cold_start)
        """
        entity_str = str(entity_id).strip()
        node_idx, is_static, is_cold = self.session_registry.resolve_node_index(entity_type, entity_str)

        if is_static:
            return node_idx, active_x_dict, False

        # Entity is novel in session: inject cold-start zero representation to maintain tensor dimensions
        current_x = active_x_dict.get(entity_type)
        if current_x is not None:
            new_idx = current_x.shape[0]
            cold_vec = torch.tensor([get_cold_start_vector(entity_type)], dtype=torch.float32, device=self.device)
            updated_x = torch.cat([current_x, cold_vec], dim=0)
            updated_x_dict = dict(active_x_dict)
            updated_x_dict[entity_type] = updated_x
            return new_idx, updated_x_dict, is_cold
        else:
            return 0, active_x_dict, is_cold

    def build_feature_dict(self, user_inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merges user inputs over the realistic genuine baseline template to ensure
        all 75 tabular and 17 dynamic features have coherent, non-degenerate values.
        Maps frontend and legacy field names to canonical model feature names.
        """
        txn_dict = dict(self.baseline_template)
        # Apply user provided inputs
        for k, v in user_inputs.items():
            if v is not None:
                txn_dict[k] = v

        # Canonical feature mapping for aliases and frontend form names
        if "geographic_disparity_km" in user_inputs and "geographic_disparity" not in user_inputs:
            txn_dict["geographic_disparity"] = float(user_inputs["geographic_disparity_km"])
            if "geographic_location_vs_ip" not in user_inputs:
                txn_dict["geographic_location_vs_ip"] = float(user_inputs["geographic_disparity_km"])

        if "user_txn_velocity_1h" in user_inputs and "transaction_velocity" not in user_inputs:
            txn_dict["transaction_velocity"] = float(user_inputs["user_txn_velocity_1h"])

        if "time_since_last_user_txn_sec" in user_inputs and "time_since_last_transaction" not in user_inputs:
            txn_dict["time_since_last_transaction"] = float(user_inputs["time_since_last_user_txn_sec"])

        if "odd_hours_flag" in user_inputs and "is_night_transaction" not in user_inputs:
            txn_dict["is_night_transaction"] = float(user_inputs["odd_hours_flag"])

        if "device_switch_flag" in user_inputs and "is_new_device_for_user" not in user_inputs:
            txn_dict["is_new_device_for_user"] = float(user_inputs["device_switch_flag"])

        if "sim_swap_flag" in user_inputs and "unusual_device_flag" not in user_inputs:
            txn_dict["unusual_device_flag"] = float(user_inputs["sim_swap_flag"])

        if "vpn_proxy_flag" in user_inputs and "unusual_ip_flag" not in user_inputs:
            txn_dict["unusual_ip_flag"] = float(user_inputs["vpn_proxy_flag"])

        if "is_collect_request" in user_inputs and "is_collection_request" not in user_inputs:
            txn_dict["is_collection_request"] = float(user_inputs["is_collect_request"])

        if str(user_inputs.get("transaction_type", "")).upper() == "COLLECT":
            txn_dict["is_collection_request"] = 1.0

        amount = float(txn_dict.get("amount", 500.0))
        txn_dict["amount"] = amount
        txn_dict["log_amount"] = math.log1p(max(0.0, amount))

        # Check if merchant is unseen/cold-start
        m_id = str(txn_dict.get("merchant_id", REFERENCE_ESTABLISHED_MERCHANT)).strip()
        u_id = str(txn_dict.get("user_id", REFERENCE_ESTABLISHED_USER)).strip()
        m_cold_start = self.session_registry.is_cold_start("MERCHANT", m_id)

        # is_unseen_merchant indicates whether the merchant is in cold-start (0 prior transactions)
        is_unseen = bool(user_inputs.get("is_unseen_merchant", m_cold_start))
        txn_dict["is_unseen_merchant"] = is_unseen

        # Causal transition: check if user has transacted with this merchant before in session/tracker
        past_um_txns = self.graph_tracker.user_merchant_txns.get((u_id, m_id), 0)
        if "is_new_merchant_for_user" not in user_inputs:
            txn_dict["is_new_merchant_for_user"] = 0.0 if past_um_txns >= 1 else (1.0 if is_unseen else 0.0)

        if is_unseen and "receiver_account_age" not in user_inputs:
            txn_dict["receiver_account_age"] = 15.0
            txn_dict["receiver_transaction_history"] = 1.0

        return txn_dict

    def evaluate_transaction(
        self,
        transaction: Dict[str, Any],
        apply_calibration: bool = True,
        update_graph: bool = False
    ) -> Dict[str, Any]:
        """
        Executes end-to-end evaluation for an arbitrary synthetic transaction:
          1. Feature extraction & background imputation
          2. Dynamic cold-start node injection
          3. Causal dynamic graph feature extraction from streaming tracker
          4. GAT model inference -> raw logit
          5. Validation-fitted Platt scaling -> calibrated probability
          6. Multi-dimensional RiskEngine
          7. Structured explainability with explicit cold-start notices
        """
        t0 = time.perf_counter()

        # Handle input validation
        if not isinstance(transaction, dict):
            raise TypeError(f"Expected transaction to be a dict, got {type(transaction).__name__}")

        # Build complete feature dictionary
        txn_features = self.build_feature_dict(transaction)

        txn_id = str(txn_features.get("transaction_id", f"TXN_SYNTH_{int(time.time()*1000)%1000000:06d}"))
        user_id = str(txn_features.get("user_id", REFERENCE_ESTABLISHED_USER)).strip()
        merchant_id = str(txn_features.get("merchant_id", REFERENCE_ESTABLISHED_MERCHANT)).strip()
        device_id = str(txn_features.get("device_id", REFERENCE_ESTABLISHED_DEVICE)).strip()
        location = str(txn_features.get("location", REFERENCE_ESTABLISHED_LOCATION)).strip()

        # 1. Resolve entity nodes with explicit cold-start handling
        current_x_dict = dict(self.x_dict)
        u_idx, current_x_dict, u_cold = self.resolve_entity_index("USER", user_id, current_x_dict)
        m_idx, current_x_dict, m_cold = self.resolve_entity_index("MERCHANT", merchant_id, current_x_dict)
        d_idx, current_x_dict, d_cold = self.resolve_entity_index("DEVICE", device_id, current_x_dict)
        l_idx, current_x_dict, l_cold = self.resolve_entity_index("LOCATION", location, current_x_dict)

        entity_idx = torch.tensor([[u_idx, m_idx, d_idx, l_idx]], dtype=torch.long, device=self.device)

        # 2. Extract and scale tabular features
        raw_feat_vector = [float(txn_features.get(f, 0.0)) for f in self.feature_names]
        try:
            scaled_feat = self.scaler.transform([raw_feat_vector])
        except Exception:
            scaled_feat = np.zeros((1, self.txn_tabular_dim), dtype=np.float32)
        txn_feat_tensor = torch.tensor(scaled_feat, dtype=torch.float32, device=self.device)

        # 3. Dynamic graph features: compute causally from online dynamic graph tracker
        ts_sec = float(txn_features.get("timestamp_seconds", time.time()))
        computed_dyn = self.graph_tracker.compute_pre_transaction_features(
            user_id, merchant_id, device_id, location, ts_sec, tid=txn_id
        )

        # Enforce explicit cold-start zero defaults for unseen entities
        if m_cold:
            computed_dyn["merchant_graph_in_degree"] = 0
            computed_dyn["merchant_connected_users_count"] = 0
            computed_dyn["merchant_recent_graph_activity_30m"] = 0
            computed_dyn["user_merchant_past_transacted_count"] = 0
        if u_cold:
            computed_dyn["user_graph_degree"] = 0
            computed_dyn["user_connected_merchants_count"] = 0
            computed_dyn["user_connected_devices_count"] = 0
            computed_dyn["user_connected_locations_count"] = 0
            computed_dyn["user_recent_graph_activity_30m"] = 0
            computed_dyn["user_merchant_past_transacted_count"] = 0
            computed_dyn["user_device_past_used_count"] = 0
            computed_dyn["user_location_past_visited_count"] = 0
        if d_cold:
            computed_dyn["device_graph_degree"] = 0
            computed_dyn["shared_device_user_count"] = 0
            computed_dyn["device_recent_graph_activity_30m"] = 0
            computed_dyn["user_device_past_used_count"] = 0
        if l_cold:
            computed_dyn["location_graph_degree"] = 0
            computed_dyn["location_connected_users_count"] = 0
            computed_dyn["location_recent_graph_activity_30m"] = 0
            computed_dyn["user_location_past_visited_count"] = 0

        # Allow caller to override or pass specific dynamic graph features (e.g. test fixtures)
        raw_dyn_dict = dict(computed_dyn)
        explicit_dyn = txn_features.get("dynamic_graph_features", {})
        if isinstance(explicit_dyn, dict) and explicit_dyn:
            raw_dyn_dict.update(explicit_dyn)

        if self.txn_dyn_graph_dim > 0:
            raw_dyn_vector = [float(raw_dyn_dict.get(f, 0.0)) for f in self.dyn_feature_names]
            if self.dyn_scaler is not None:
                scaled_dyn = self.dyn_scaler.transform([raw_dyn_vector])
            else:
                scaled_dyn = [raw_dyn_vector]
            dyn_feat_tensor = torch.tensor(scaled_dyn, dtype=torch.float32, device=self.device)
        else:
            dyn_feat_tensor = torch.empty((1, 0), dtype=torch.float32, device=self.device)

        # 4. Model Forward Pass (Optimized Static Embedding Fast-Path)
        try:
            with torch.no_grad():
                # If all entities are known static nodes and precomputed static embeddings exist,
                # evaluate directly through entity_aggregator and classifier (0.05ms vs 80ms)
                if (
                    self.static_node_embeddings is not None
                    and not (u_cold or m_cold or d_cold or l_cold)
                    and u_idx < self.static_node_embeddings["USER"].shape[0]
                    and m_idx < self.static_node_embeddings["MERCHANT"].shape[0]
                    and d_idx < self.static_node_embeddings["DEVICE"].shape[0]
                    and l_idx < self.static_node_embeddings["LOCATION"].shape[0]
                ):
                    h_u = self.static_node_embeddings["USER"][u_idx:u_idx + 1]
                    h_m = self.static_node_embeddings["MERCHANT"][m_idx:m_idx + 1]
                    h_d = self.static_node_embeddings["DEVICE"][d_idx:d_idx + 1]
                    h_l = self.static_node_embeddings["LOCATION"][l_idx:l_idx + 1]
                    h_ent = torch.cat([h_u, h_m, h_d, h_l], dim=-1)
                    h_rep = self.model.entity_aggregator(h_ent)

                    fusion_components = []
                    if txn_feat_tensor.shape[1] > 0:
                        fusion_components.append(txn_feat_tensor)
                    if dyn_feat_tensor.shape[1] > 0:
                        fusion_components.append(dyn_feat_tensor)
                    fusion_components.append(h_rep)
                    fused_vector = torch.cat(fusion_components, dim=-1)
                    raw_logit_tensor = self.model.classifier(fused_vector).squeeze(-1)
                else:
                    raw_logit_tensor = self.model(
                        x_dict=current_x_dict,
                        edge_index_dict=self.edge_index_dict,
                        txn_tabular_features=txn_feat_tensor,
                        txn_dynamic_graph_features=dyn_feat_tensor,
                        entity_indices=entity_idx
                    )
                raw_logit = float(raw_logit_tensor.item())
        except Exception as exc:
            # Safe fallback if PyTorch evaluation fails
            raw_logit = 0.0

        raw_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw_logit))))

        # 5. Validation-Fitted Platt Calibration: sigma(a * z + b)
        if apply_calibration:
            calibrated_logit = self.platt_slope * raw_logit + self.platt_intercept
            calibrated_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, calibrated_logit))))
            eval_prob = float(calibrated_prob)
        else:
            calibrated_logit = raw_logit
            eval_prob = float(raw_prob)

        # 6. Pass calibrated probability into existing Risk Engine
        dyn_graph_summary = {
            "merchant_graph_in_degree": 0 if m_cold else int(raw_dyn_dict.get("merchant_graph_in_degree", 0)),
            "user_graph_degree": 0 if u_cold else int(raw_dyn_dict.get("user_graph_degree", 0)),
            "shared_device_user_count": 0 if d_cold else int(raw_dyn_dict.get("shared_device_user_count", 0)),
            "user_recent_graph_activity_30m": 0 if u_cold else int(raw_dyn_dict.get("user_recent_graph_activity_30m", 0)),
            "is_unseen_merchant": m_cold
        }

        eval_txn = dict(txn_features)
        eval_txn["transaction_id"] = txn_id
        eval_txn["user_id"] = user_id
        eval_txn["merchant_id"] = merchant_id
        eval_txn["device_id"] = device_id
        eval_txn["location"] = location
        # Zero-leakage constraint: remove ground-truth label if present
        eval_txn.pop("is_fraud", None)

        explanation = self.explanation_generator.explain_transaction(
            transaction=eval_txn,
            fraud_probability=eval_prob,
            dynamic_graph_features=dyn_graph_summary
        )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Pre-transaction lifecycle states (strictly causal: state BEFORE current transaction commit)
        pre_m_state = self.session_registry.get_lifecycle_state("MERCHANT", merchant_id)
        pre_u_state = self.session_registry.get_lifecycle_state("USER", user_id)
        pre_d_state = self.session_registry.get_lifecycle_state("DEVICE", device_id)
        pre_l_state = self.session_registry.get_lifecycle_state("LOCATION", location)

        # Optional stateful commit if requested
        if update_graph:
            self.graph_tracker.update_state(user_id, merchant_id, device_id, location, ts_sec)
            self.session_registry.commit_transaction(user_id, merchant_id, device_id, location, ts_sec, txn_id)

        # Construct explicit cold-start status notes
        cold_start_notes = []
        if m_cold:
            cold_start_notes.append({
                "entity": "MERCHANT",
                "entity_id": merchant_id,
                "status": "COLD_START_UNSEEN",
                "description": (
                    f"Merchant '{merchant_id}' is not present in payment graph history (0 prior edges). "
                    "Inference applied cold-start zero default vector with validation-fitted Platt calibration "
                    "to prevent false alarm elevation."
                )
            })
        else:
            if pre_m_state == EntityLifecycleState.WARMING:
                k_m = self.session_registry.get_entity_profile("MERCHANT", merchant_id).committed_transactions
                cold_start_notes.append({
                    "entity": "MERCHANT",
                    "entity_id": merchant_id,
                    "status": "SESSION_WARMING",
                    "description": f"Merchant '{merchant_id}' has {k_m} prior transactions in current session. Dynamic graph features active."
                })

        if u_cold:
            cold_start_notes.append({
                "entity": "USER",
                "entity_id": user_id,
                "status": "COLD_START_NEW_USER",
                "description": f"User '{user_id}' has no prior transactions. Baseline account profile assumed."
            })
        else:
            if pre_u_state == EntityLifecycleState.WARMING:
                k_u = self.session_registry.get_entity_profile("USER", user_id).committed_transactions
                cold_start_notes.append({
                    "entity": "USER",
                    "entity_id": user_id,
                    "status": "SESSION_WARMING",
                    "description": f"User '{user_id}' has {k_u} prior transactions in current session. Dynamic graph features active."
                })

        result = {
            "transaction_id": txn_id,
            "decision": explanation["decision"],
            "final_risk_score": explanation["final_risk_score"],
            "risk_level": explanation["risk_level"],
            "fraud_probability": round(eval_prob, 4),
            "raw_gat_logit": round(raw_logit, 4),
            "component_scores": explanation["component_scores"],
            "summary": explanation["summary"],
            "top_factors": explanation.get("top_factors", []),
            "triggered_rules": explanation.get("triggered_rules", []),
            "detection_latency_ms": round(latency_ms, 2),
            "is_unseen_merchant": m_cold,
            "graph_context": {
                "user_graph_degree": dyn_graph_summary.get("user_graph_degree", 0),
                "merchant_graph_degree": 0 if m_cold else dyn_graph_summary.get("merchant_graph_in_degree", 0),
                "device_graph_degree": 0 if d_cold else int(raw_dyn_dict.get("device_graph_degree", 0)),
                "location_graph_degree": 0 if l_cold else int(raw_dyn_dict.get("location_graph_degree", 0)),
                "shared_device_users": dyn_graph_summary.get("shared_device_user_count", 0),
                "user_burst_30m": dyn_graph_summary.get("user_recent_graph_activity_30m", 0),
                "is_cold_start": m_cold or dyn_graph_summary.get("merchant_graph_in_degree", 0) == 0,
                "entity_lifecycle": {
                    "merchant_state": pre_m_state.value,
                    "user_state": pre_u_state.value,
                    "device_state": pre_d_state.value,
                    "location_state": pre_l_state.value,
                }
            },
            "inputs": {
                "amount_inr": float(txn_features.get("amount", 500.0)),
                "user_id": user_id,
                "merchant_id": merchant_id,
                "device_id": device_id,
                "location": location,
                "transaction_type": str(txn_features.get("transaction_type", "P2M")),
                "is_unseen_merchant": m_cold
            },
            "model_outputs": {
                "checkpoint": self.model_path.name,
                "raw_logit": round(raw_logit, 4),
                "raw_probability": round(raw_prob, 4),
                "calibration_applied": bool(apply_calibration),
                "platt_parameters": {
                    "slope_a": self.platt_slope,
                    "intercept_b": self.platt_intercept,
                    "source": "Validation Logits Fit (Merchant-Disjoint Study)"
                },
                "calibrated_logit": round(calibrated_logit, 4),
                "calibrated_probability": round(eval_prob, 4),
                "model_risk_score": explanation["component_scores"].get("model_risk", round(eval_prob * 100.0, 2))
            },
            "risk_engine": {
                "final_risk_score": explanation["final_risk_score"],
                "risk_level": explanation["risk_level"],
                "decision": explanation["decision"],
                "thresholds": {
                    "low_max": self.low_max,
                    "medium_max": self.medium_max,
                    "high_min": self.high_min
                },
                "weights_configured": self.weights,
                "component_scores": explanation["component_scores"]
            },
            "explainability": {
                "summary": explanation["summary"],
                "top_factors": explanation.get("top_factors", []),
                "triggered_rules": explanation.get("triggered_rules", []),
                "graph_evidence": explanation.get("graph_evidence", []),
                "cold_start_entities": cold_start_notes
            },
            "dynamic_graph_features": raw_dyn_dict,
            "benchmark_latency_ms": round(latency_ms, 2),
            "demo_metadata": {
                "synthetic_mode": True,
                "disconnected_from_payment_rails": True,
                "production_certified": False,
                "legal_disclaimer": (
                    "DEMO ENVIRONMENT ONLY. Disconnected from live payment rails. "
                    "Evaluates simulated or offline transaction payloads. Not certified for production banking."
                )
            }
        }
        return result

    def record_transaction(self, transaction: Dict[str, Any]) -> None:
        """Commits a transaction event to the online dynamic graph tracker and session registry state."""
        u = str(transaction.get("user_id", "")).strip()
        m = str(transaction.get("merchant_id", "")).strip()
        d = str(transaction.get("device_id", "")).strip()
        l = str(transaction.get("location", "")).strip()
        ts = float(transaction.get("timestamp_seconds", time.time()))
        tid = str(transaction.get("transaction_id", ""))
        self.graph_tracker.update_state(u, m, d, l, ts)
        self.session_registry.commit_transaction(u, m, d, l, ts, tid)

    def get_preset_scenarios(self) -> Dict[str, Dict[str, Any]]:
        """Returns structured presets for demonstration scenarios."""
        return {
            "routine_retail": {
                "id": "routine_retail",
                "title": "1. Routine Grocery Purchase (Established Merchant)",
                "description": "Standard ₹650 grocery purchase at verified merchant. Normal user cadence, familiar device/location.",
                "expected_decision": "ALLOW",
                "transaction": {
                    "amount": 650.0,
                    "user_id": REFERENCE_ESTABLISHED_USER,
                    "merchant_id": REFERENCE_ESTABLISHED_MERCHANT,
                    "device_id": REFERENCE_ESTABLISHED_DEVICE,
                    "location": REFERENCE_ESTABLISHED_LOCATION,
                    "transaction_type": "P2M",
                    "authentication_attempts": 1,
                    "failed_transaction_count": 0,
                    "rapid_transaction_flag": 0,
                    "time_since_last_transaction": 7200.0,
                    "geographic_disparity_km": 1.2
                }
            },
            "unseen_merchant_clean": {
                "id": "unseen_merchant_clean",
                "title": "2. First-Time Purchase at Unseen Merchant (Cold-Start Generalization)",
                "description": "₹1,450 payment at brand new neighborhood store (0 graph history). GAT degree fallback + Platt calibration prevents false alarm.",
                "expected_decision": "ALLOW",
                "transaction": {
                    "amount": 1450.0,
                    "user_id": REFERENCE_ESTABLISHED_USER,
                    "merchant_id": "MRC_LOCAL_ARTISAN_BAKERY_9912",
                    "device_id": REFERENCE_ESTABLISHED_DEVICE,
                    "location": REFERENCE_ESTABLISHED_LOCATION,
                    "transaction_type": "P2M",
                    "is_unseen_merchant": True,
                    "receiver_account_age": 15.0,
                    "receiver_transaction_history": 1.0,
                    "authentication_attempts": 1,
                    "failed_transaction_count": 0,
                    "rapid_transaction_flag": 0,
                    "time_since_last_transaction": 3600.0,
                    "geographic_disparity_km": 2.5
                }
            },
            "borderline_mfa": {
                "id": "borderline_mfa",
                "title": "3. Moderate Velocity Deviation (MFA Required)",
                "description": "₹22,500 transfer from newly registered secondary device with multiple authentication trials and rapid succession. Prompts step-up auth.",
                "expected_decision": "MFA_REQUIRED",
                "transaction": {
                    "amount": 22500.0,
                    "user_id": REFERENCE_ESTABLISHED_USER,
                    "merchant_id": REFERENCE_ESTABLISHED_MERCHANT,
                    "device_id": "DEV_NEW_TABLET_SECONDARY",
                    "location": REFERENCE_ESTABLISHED_LOCATION,
                    "transaction_type": "P2M",
                    "user_txn_velocity_1h": 4,
                    "transaction_velocity": 4.0,
                    "authentication_attempts": 3,
                    "failed_transaction_count": 2,
                    "rapid_transaction_flag": 1.0,
                    "time_since_last_transaction": 15.0,
                    "is_new_device_for_user": 1.0,
                    "unusual_device_flag": 1.0,
                    "amount_deviation_from_user_mean": 2.5,
                    "amount_to_historical_mean_ratio": 3.5,
                    "geographic_disparity_km": 15.0
                }
            },
            "account_takeover_block": {
                "id": "account_takeover_block",
                "title": "4. Critical Account Takeover / SIM Clone (Block/Flag)",
                "description": "₹85,000 transfer from stolen hardware across high geographic disparity with multiple failed PIN attempts and rapid velocity.",
                "expected_decision": "BLOCK_OR_FLAG",
                "transaction": {
                    "amount": 85000.0,
                    "user_id": REFERENCE_ESTABLISHED_USER,
                    "merchant_id": REFERENCE_ESTABLISHED_MERCHANT,
                    "device_id": "DEV_COMPROMISED_EMULATOR_X86",
                    "location": "LOC_REMOTE_IP_PROXY_3901",
                    "transaction_type": "P2M",
                    "authentication_attempts": 3,
                    "failed_transaction_count": 3,
                    "rapid_transaction_flag": 1.0,
                    "time_since_last_transaction": 5.0,
                    "geographic_disparity_km": 350.0,
                    "is_new_device_for_user": 1.0,
                    "is_new_location_for_user": 1.0,
                    "dynamic_graph_features": {
                        "shared_device_user_count": 6,
                        "user_recent_graph_activity_30m": 7,
                        "merchant_graph_in_degree": 1
                    }
                }
            },
            "phishing_collect_block": {
                "id": "phishing_collect_block",
                "title": "5. Urgent Collect Request Phishing Scam (Block/Flag)",
                "description": "₹32,000 inbound collect request from unverified handle at cold-start VPA with urgent keywords, failed attempts, and pasted PIN.",
                "expected_decision": "BLOCK_OR_FLAG",
                "transaction": {
                    "amount": 32000.0,
                    "user_id": REFERENCE_ESTABLISHED_USER,
                    "merchant_id": "MRC_URGENT_REFUND_SCAM_VPA",
                    "device_id": REFERENCE_ESTABLISHED_DEVICE,
                    "location": REFERENCE_ESTABLISHED_LOCATION,
                    "transaction_type": "COLLECT",
                    "is_unseen_merchant": True,
                    "is_collection_request": 1.0,
                    "pin_entry_pasted": 1.0,
                    "has_urgent_keywords": 1.0,
                    "handle_unverified": 1.0,
                    "request_amount_roundness": 1.0,
                    "authentication_attempts": 2,
                    "failed_transaction_count": 1,
                    "time_between_link_click_and_transaction": 3.0,
                    "session_source_link": 1.0,
                    "has_url_referrer": 1.0,
                    "unusual_ip_flag": 1.0,
                    "receiver_account_age": 0.0,
                    "receiver_transaction_history": 0.0,
                    "dynamic_graph_features": {
                        "merchant_graph_in_degree": 0,
                        "merchant_connected_users_count": 0
                    }
                }
            }
        }
