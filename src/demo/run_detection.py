#!/usr/bin/env python3
"""
Terminal End-to-End Testing Interface for UPI Fraud Detection.
Executes the complete production pipeline:
  Transaction Input
  → Observable Preprocessing & Tabular Features
  → Dynamic Graph Structural Features
  → Hybrid GAT Deep Model Inference
  → Fraud Probability Computation
  → Multi-Dimensional Risk Engine
  → Explainability & Top Risk Factors
  → Final Decision Policy
  → Latency Benchmarking
"""

import sys
import os
import time
import argparse
import random
from pathlib import Path
from typing import Dict, Any, List, Optional

# Ensure project root is on sys.path regardless of execution CWD
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch

from src.explainability.explanation_generator import ExplanationGenerator


class UPIDetectionDemo:
    """
    Terminal Demo Runner for the end-to-end UPI fraud detection pipeline.
    Loads processed data, trained GAT checkpoint, dynamic graph topology,
    Risk Engine, and Explainability modules.
    """
    def __init__(
        self,
        clean_path: Optional[str] = None,
        features_path: Optional[str] = None,
        labels_path: Optional[str] = None,
        graph_pt_path: Optional[str] = None,
        model_path: Optional[str] = None,
        config_path: Optional[str] = None
    ):
        # Resolve file paths relative to PROJECT_ROOT
        self.clean_path = Path(clean_path) if clean_path else PROJECT_ROOT / "data/processed/transactions_clean.csv"
        self.features_path = Path(features_path) if features_path else PROJECT_ROOT / "data/processed/transaction_features.csv"
        self.labels_path = Path(labels_path) if labels_path else PROJECT_ROOT / "data/processed/labels.csv"
        self.graph_pt_path = Path(graph_pt_path) if graph_pt_path else PROJECT_ROOT / "data/graph/graph_data.pt"
        self.model_path = Path(model_path) if model_path else PROJECT_ROOT / "models/gat/gat_model.pt"
        self.config_path = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"

        self._validate_files()

        # Measure engine initialization time
        t0 = time.perf_counter()
        self._load_datasets()
        self.generator = ExplanationGenerator(config_path=str(self.config_path))
        self.init_time_ms = (time.perf_counter() - t0) * 1000.0

    def _validate_files(self) -> None:
        """Verifies that all required dataset and model files exist."""
        required_files = [
            ("Clean transactions dataset", self.clean_path),
            ("Engineered features dataset", self.features_path),
            ("Evaluation labels dataset", self.labels_path),
            ("Graph artifact", self.graph_pt_path),
            ("GAT model checkpoint", self.model_path),
            ("Configuration file", self.config_path),
        ]
        missing = [f"{desc} ({path})" for desc, path in required_files if not path.exists()]
        if missing:
            missing_msg = "\n  - ".join(missing)
            raise FileNotFoundError(
                f"Required pipeline files are missing:\n  - {missing_msg}\n"
                "Please verify that preprocessing, graph construction, and model training stages are complete."
            )

    def _load_datasets(self) -> None:
        """Loads clean transactions, engineered features, labels, and dynamic graph features."""
        self.clean_df = pd.read_csv(self.clean_path)
        self.features_df = pd.read_csv(self.features_path)
        self.labels_df = pd.read_csv(self.labels_path)

        # Build fast lookup indexes by transaction_id
        self.clean_lookup = {
            str(row["transaction_id"]): row.to_dict()
            for _, row in self.clean_df.iterrows()
        }
        self.features_lookup = {
            str(row["transaction_id"]): row.to_dict()
            for _, row in self.features_df.iterrows()
        }
        self.labels_lookup = {
            str(row["transaction_id"]): int(row["is_fraud"])
            for _, row in self.labels_df.iterrows()
        }

        # Load dynamic graph features from graph_data.pt
        graph_payload = torch.load(self.graph_pt_path, weights_only=False, map_location="cpu")
        dyn_list = graph_payload.get("dynamic_graph_features", [])
        self.dynamic_graph_lookup = {
            str(d["transaction_id"]): d
            for d in dyn_list
            if "transaction_id" in d
        }

        self.all_transaction_ids = list(self.features_lookup.keys())

    def run_detection(
        self,
        transaction_id: str,
        display: bool = True
    ) -> Dict[str, Any]:
        """
        Executes end-to-end detection, scoring, explanation, and latency benchmarking
        for a single transaction ID.

        Args:
            transaction_id: The unique UPI transaction identifier.
            display: Whether to print the formatted terminal dashboard.

        Returns:
            Dictionary containing the full structured output and latency measurement.
        """
        transaction_id_str = str(transaction_id).strip()
        if transaction_id_str not in self.features_lookup:
            raise KeyError(
                f"Transaction ID '{transaction_id_str}' not found.\n"
                f"Please provide a valid transaction ID from {self.clean_path}"
            )

        # 1. Retrieve observable clean metadata, predictive features, and dynamic graph features
        clean_txn = self.clean_lookup.get(transaction_id_str, {})
        feat_txn = self.features_lookup[transaction_id_str]
        dyn_feat = self.dynamic_graph_lookup.get(transaction_id_str, {})

        # STRICT ZERO-LEAKAGE GUARANTEE: Remove target label 'is_fraud' before any inference
        eval_txn = {k: v for k, v in feat_txn.items() if k != "is_fraud"}
        eval_dyn = {k: v for k, v in dyn_feat.items() if k != "is_fraud"}

        # 2. Execute Detection Pipeline & Measure Pure Inference Latency
        # Pipeline: Feature retrieval -> dynamic graph feature retrieval -> GAT inference -> Risk Engine -> Explainability
        t_start = time.perf_counter()
        explanation_result = self.generator.explain_transaction(
            transaction=eval_txn,
            dynamic_graph_features=eval_dyn
        )
        t_end = time.perf_counter()

        latency_ms = (t_end - t_start) * 1000.0
        explanation_result["detection_latency_ms"] = round(latency_ms, 2)

        # 3. Retrieve Ground Truth for evaluation/reference ONLY (never passed into model)
        ground_truth_label = self.labels_lookup.get(transaction_id_str, None)
        explanation_result["ground_truth_label"] = ground_truth_label

        if display:
            self.display_transaction_report(clean_txn, eval_txn, eval_dyn, explanation_result)

        return explanation_result

    def display_transaction_report(
        self,
        clean_txn: Dict[str, Any],
        feat_txn: Dict[str, Any],
        dyn_feat: Dict[str, Any],
        res: Dict[str, Any]
    ) -> None:
        """Formats and prints the full terminal dashboard."""
        txn_id = res["transaction_id"]
        amt = float(clean_txn.get("amount", feat_txn.get("amount", 0.0)))
        user = clean_txn.get("user_id", feat_txn.get("user_id", "N/A"))
        merch = clean_txn.get("merchant_id", feat_txn.get("merchant_id", "N/A"))
        dev = clean_txn.get("device_id", feat_txn.get("device_id", "N/A"))
        loc = clean_txn.get("location", feat_txn.get("location", "N/A"))
        ttype = clean_txn.get("transaction_type", "P2M / UPI Transfer")
        ts = clean_txn.get("timestamp_raw", clean_txn.get("timestamp_seconds", "N/A"))

        prob = res["fraud_probability"]
        comp = res.get("component_scores", {})
        final_score = res["final_risk_score"]
        level = res["risk_level"]
        decision = res["decision"]
        summary = res["summary"]
        top_factors = res.get("top_factors", [])
        graph_evidence = res.get("graph_evidence", [])
        triggered_rules = res.get("triggered_rules", [])
        latency_ms = res["detection_latency_ms"]
        gt = res.get("ground_truth_label", None)

        # Graph Metrics from dynamic graph features
        u_deg = dyn_feat.get("user_graph_degree", feat_txn.get("user_graph_degree", 0))
        m_deg = dyn_feat.get("merchant_connected_users_count", dyn_feat.get("merchant_graph_in_degree", feat_txn.get("merchant_graph_in_degree", 0)))
        d_users = dyn_feat.get("shared_device_user_count", dyn_feat.get("device_graph_degree", feat_txn.get("device_graph_degree", 0)))
        u_burst = dyn_feat.get("user_recent_graph_activity_30m", feat_txn.get("user_recent_graph_activity_30m", 0))

        print("\n" + "=" * 60)
        print("        UPI FRAUD DETECTION — REAL-TIME DEMO")
        print("=" * 60)

        print("\nTRANSACTION")
        print("-" * 60)
        print(f"Transaction ID:   {txn_id}")
        print(f"Amount:           ₹{amt:,.2f}")
        print(f"User:             {user}")
        print(f"Merchant:         {merch}")
        print(f"Device:           {dev}")
        print(f"Location:         {loc}")
        print(f"Transaction Type: {ttype}")
        print(f"Timestamp:        {ts}")

        print("\nHYBRID GAT")
        print("-" * 60)
        print(f"Fraud Probability: {prob:.4f} ({prob*100:.2f}%)")
        print(f"Model Risk:        {comp.get('model_risk', prob*100):.2f} / 100.0")

        print("\nRISK ENGINE")
        print("-" * 60)
        print(f"Transaction Risk:     {comp.get('transaction_risk', 0.0):.2f} / 100.0")
        print(f"Behavioral Risk:      {comp.get('behavioral_risk', 0.0):.2f} / 100.0")
        print(f"Graph Risk:           {comp.get('graph_risk', 0.0):.2f} / 100.0")
        print(f"Device/Location Risk: {comp.get('device_location_risk', 0.0):.2f} / 100.0")
        print(f"Final Risk Score:     {final_score:.2f} / 100.0")
        print(f"Risk Level:           {level}")
        print(f"Decision:             {decision}")

        print("\nEXPLAINABILITY")
        print("-" * 60)
        if not top_factors:
            print("Reason 1: Normal transaction profile conforming to user baseline.")
        else:
            for idx, tf in enumerate(top_factors[:3], 1):
                pts = float(tf.get("contribution", 0.0))
                print(f"Reason {idx}: {tf['factor']} (+{pts:.1f} pts)")
        print(f"Summary:  {summary}")

        print("\nGRAPH EVIDENCE")
        print("-" * 60)
        print(f"User Graph Degree:     {u_deg}")
        print(f"Merchant Connectivity: {m_deg} connected user(s)")
        print(f"Device Connectivity:   {d_users} shared user(s)")
        print(f"Recent Graph Activity: {u_burst} txn(s) in last 30m")
        print("Suspicious/Relevant Graph Evidence:")
        if not graph_evidence:
            print("  * Standard Topological Connectivity: Entity connections align with standard baseline graph topology.")
        else:
            for ge in graph_evidence:
                print(f"  * {ge['factor']}: {ge['historical_context']}")

        print("\nTRIGGERED RULES")
        print("-" * 60)
        if not triggered_rules:
            print("  (None — no risk threshold breached)")
        else:
            for r in triggered_rules:
                pts = float(r.get("points_added", 0.0))
                desc = r.get("description", "")
                print(f"  [{r['rule_id']}] → +{pts:.1f} pts ({desc})")

        print("\nLATENCY")
        print("-" * 60)
        print(f"Total Detection Latency: {latency_ms:.2f} ms")

        print("=" * 60)
        if gt is not None:
            gt_text = "FRAUD" if gt == 1 else "LEGITIMATE"
            match = "MATCH" if (gt == 1 and decision in ["MFA_REQUIRED", "BLOCK_OR_FLAG"]) or (gt == 0 and decision == "ALLOW") else "EVAL_DISCREPANCY"
            print(f"GROUND TRUTH (evaluation only): {gt_text} [{match}]")
            print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="UPI Fraud Detection — Real-Time Terminal Demo Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 src/demo/run_detection.py --random
  python3 src/demo/run_detection.py --samples 5
  python3 src/demo/run_detection.py --transaction-id 7d4e9561-000c-44c8-84e4-54af2c4ac209
  python3 src/demo/run_detection.py --interactive
        """
    )
    parser.add_argument("--random", action="store_true", help="Evaluate 1 random transaction from the dataset")
    parser.add_argument("--samples", type=int, default=None, help="Evaluate N transactions and display summary")
    parser.add_argument("--transaction-id", "--transaction_id", "-t", type=str, default=None, help="Evaluate a specific transaction ID")
    parser.add_argument("--interactive", "-i", action="store_true", help="Launch interactive evaluation session")
    parser.add_argument("--scenario", "-s", type=int, choices=[1, 2, 3, 4, 5], help="Run a specific pre-configured demo scenario (1-5)")
    parser.add_argument("--engine", choices=["default", "legacy"], default="default", help="Engine to use: default (Hybrid GAT + Platt calibration) or legacy")

    args = parser.parse_args()

    if args.scenario:
        from src.demo.demo_engine import DemoEngine
        from scripts.run_demo import print_scenario_report
        engine = DemoEngine()
        print_scenario_report(args.scenario, engine)
        return

    if args.engine == "default" and args.interactive:
        from src.demo.demo_engine import DemoEngine
        from scripts.run_demo import run_cli_interactive
        engine = DemoEngine()
        run_cli_interactive(engine)
        return

    # Initialize demo engine
    try:
        demo = UPIDetectionDemo()
    except FileNotFoundError as fe:
        print(f"\nERROR: {fe}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: Failed to initialize detection engine: {e}")
        sys.exit(1)

    print(f"Model initialization time: {demo.init_time_ms:.1f} ms | Total Available Transactions: {len(demo.all_transaction_ids):,}")

    # Mode 1: Interactive REPL
    if args.interactive:
        print("\n" + "=" * 60)
        print("          UPI FRAUD DETECTION INTERACTIVE CLI")
        print("=" * 60)
        print("Commands:")
        print("  - Enter any valid transaction ID")
        print("  - Type 'random' to test a random transaction")
        print("  - Type 'samples N' (e.g. 'samples 5') to test N transactions")
        print("  - Type 'exit' or 'quit' to close")
        print("=" * 60)

        while True:
            try:
                user_input = input("\n[UPI-Demo] Enter Transaction ID or command: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ["exit", "quit", "q"]:
                    print("Exiting interactive demo.")
                    break
                elif user_input.lower() == "random":
                    rand_id = random.choice(demo.all_transaction_ids)
                    demo.run_detection(rand_id)
                elif user_input.lower().startswith("samples"):
                    parts = user_input.split()
                    n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 5
                    for sample_id in random.sample(demo.all_transaction_ids, min(n, len(demo.all_transaction_ids))):
                        demo.run_detection(sample_id)
                else:
                    try:
                        demo.run_detection(user_input)
                    except KeyError as ke:
                        err_msg = ke.args[0] if ke.args else str(ke)
                        print(f"\nERROR: {err_msg}")
                    except Exception as e:
                        print(f"\nERROR during inference: {e}")
            except (KeyboardInterrupt, EOFError):
                print("\nSession interrupted. Exiting.")
                break

    # Mode 2: Specific Transaction ID
    elif args.transaction_id:
        try:
            demo.run_detection(args.transaction_id)
        except KeyError as ke:
            err_msg = ke.args[0] if ke.args else str(ke)
            print(f"\nERROR: {err_msg}")
            sys.exit(1)
        except Exception as e:
            print(f"\nERROR during inference: {e}")
            sys.exit(1)

    # Mode 3: Multiple Samples
    elif args.samples is not None:
        n_samples = max(1, args.samples)
        sample_ids = random.sample(demo.all_transaction_ids, min(n_samples, len(demo.all_transaction_ids)))
        latencies = []
        decisions = {"ALLOW": 0, "MFA_REQUIRED": 0, "BLOCK_OR_FLAG": 0}

        print(f"\nRunning detection on {len(sample_ids)} transactions...")
        for s_id in sample_ids:
            try:
                res = demo.run_detection(s_id)
                latencies.append(res["detection_latency_ms"])
                decisions[res["decision"]] = decisions.get(res["decision"], 0) + 1
            except Exception as e:
                print(f"Error processing transaction {s_id}: {e}")

        if latencies:
            print("\n" + "=" * 60)
            print("                    BATCH SUMMARY")
            print("=" * 60)
            print(f"Total Transactions Processed: {len(latencies)}")
            print(f"Decisions Breakdown:")
            for dec, count in decisions.items():
                pct = count / len(latencies) * 100.0
                print(f"  - {dec:<14}: {count:4d} ({pct:5.1f}%)")
            print(f"Latency Statistics:")
            print(f"  - Mean Latency:  {sum(latencies)/len(latencies):.2f} ms")
            print(f"  - Min Latency:   {min(latencies):.2f} ms")
            print(f"  - Max Latency:   {max(latencies):.2f} ms")
            print("=" * 60)

    # Mode 4: Default / Single Random Sample
    else:
        rand_id = random.choice(demo.all_transaction_ids)
        demo.run_detection(rand_id)


if __name__ == "__main__":
    main()
