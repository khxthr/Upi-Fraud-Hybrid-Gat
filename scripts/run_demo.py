#!/usr/bin/env python3
"""
UPI Fraud Detection — Unified Demonstration Entry Point.

Supports:
  1. Interactive Web Studio:
       python3 scripts/run_demo.py --web [--port 8080]
  2. Terminal Interactive REPL:
       python3 scripts/run_demo.py --cli
  3. Pre-Configured Demo Scenarios:
       python3 scripts/run_demo.py --scenario 1  (or 2, 3, 4, 5)
  4. Batch Dataset Benchmark:
       python3 scripts/run_demo.py --samples 5
"""

import sys
import argparse
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.demo.demo_engine import DemoEngine


def print_scenario_report(scenario_num: int, engine: DemoEngine):
    """Executes and formats a specific scenario in terminal."""
    scenarios_dict = engine.get_preset_scenarios()
    scenarios_list = list(scenarios_dict.values())
    if scenario_num < 1 or scenario_num > len(scenarios_list):
        print(f"Error: Invalid scenario number {scenario_num}. Available: 1 to {len(scenarios_list)}")
        return

    sc = scenarios_list[scenario_num - 1]
    payload = sc.get("transaction", sc.get("payload", {}))
    name = sc.get("title", sc.get("name", f"Scenario {scenario_num}"))
    expected_dec = sc.get("expected_decision", "ALLOW")
    print("\n" + "=" * 68)
    print(f"  SCENARIO {scenario_num}: {name.upper()}")
    print("=" * 68)
    print(f"Description: {sc.get('description', '')}")
    print(f"Expected:    {expected_dec}")
    print("-" * 68)

    res = engine.evaluate_transaction(payload)

    print("\n[TRANSACTION INPUT]")
    print(f"  Amount:             ₹{payload.get('amount', 0):,.2f}")
    print(f"  User ID:            {payload.get('user_id')}")
    print(f"  Merchant ID:        {payload.get('merchant_id')}")
    print(f"  Unseen Merchant:    {payload.get('is_unseen_merchant', False)}")
    print(f"  Velocity (1h/24h):   {payload.get('user_txn_velocity_1h')}/{payload.get('user_txn_velocity_24h')}")
    print(f"  Rapid Burst:        {bool(payload.get('rapid_transaction_flag', 0))}")
    print(f"  Device / SIM Swap:  {bool(payload.get('device_switch_flag', 0))} / {bool(payload.get('sim_swap_flag', 0))}")

    print("\n[HYBRID GAT INFERENCE & CALIBRATION]")
    print(f"  Raw GAT Logit:      {res['raw_gat_logit']:+.4f}")
    print(f"  Platt Calibrated P: {res['fraud_probability'] * 100:.2f}% (a=3.6003, b=-1.9039)")
    print(f"  Inference Latency:  {res['detection_latency_ms']:.2f} ms")

    print("\n[RISK ENGINE MULTI-DIMENSIONAL BREAKDOWN]")
    print(f"  Composite Risk:     {res['final_risk_score']:.2f} / 100.0  [Band: {res['risk_level']}]")
    print(f"  Operational Action: {res['decision']}")
    print("  Component Scores:")
    for comp_k, comp_v in res.get("component_scores", {}).items():
        print(f"    - {comp_k:<18}: {comp_v:5.1f} / 100.0")

    print("\n[EXPLAINABILITY & GRAPH EVIDENCE]")
    print(f"  Summary: {res['summary']}")
    for factor in res.get("top_factors", []):
        print(f"    ▸ {factor.get('description', factor)}")
    for rule in res.get("triggered_rules", []):
        print(f"    ⚠️ [RULE TRIGGERED] {rule.get('description', rule)}")

    g_ctx = res.get("graph_context", {})
    if g_ctx.get("is_cold_start", False):
        print("\n[GRAPH TOPOLOGY NOTICE]")
        print("  ⚡ Cold-Start Merchant: Zero-vector dynamic graph embedding fallback engaged.")
        print("     In-degree: 0 | Neighbor context: Unavailable | Prediction based on tabular priors.")

    print("\n" + "=" * 68)
    print("  DEMO NOTICE: Transaction evaluated in offline sandbox.")
    print("=" * 68 + "\n")


def run_cli_interactive(engine: DemoEngine):
    """Runs interactive terminal REPL."""
    print("\n" + "=" * 68)
    print("        UPI FRAUD DETECTION — INTERACTIVE CLI")
    print("=" * 68)
    print("Commands:")
    print("  1-5                 : Run pre-configured scenarios 1 to 5")
    print("  custom              : Enter custom synthetic transaction parameters")
    print("  dataset <TXN_ID>    : Evaluate an existing transaction ID from dataset")
    print("  random              : Test a random transaction from the evaluation set")
    print("  quit / exit         : Exit REPL")
    print("=" * 68)

    while True:
        try:
            cmd = input("\n[UPI-Demo] Enter command or scenario (1-5): ").strip()
            if not cmd:
                continue
            if cmd.lower() in ["quit", "exit", "q"]:
                print("Exiting demonstration.")
                break
            elif cmd in ["1", "2", "3", "4", "5"]:
                print_scenario_report(int(cmd), engine)
            elif cmd.lower() == "random":
                rand_id = engine.all_transaction_ids[0]
                res = engine.evaluate_transaction_by_id(rand_id)
                print(f"\nRandom Transaction: {rand_id}")
                print(f"  Decision: {res['decision']} | Score: {res['final_risk_score']:.2f} | Latency: {res['detection_latency_ms']:.2f}ms")
            elif cmd.lower().startswith("dataset"):
                parts = cmd.split(maxsplit=1)
                if len(parts) < 2:
                    print("Usage: dataset <transaction_id>")
                    continue
                try:
                    res = engine.evaluate_transaction_by_id(parts[1].strip())
                    print(f"\nEvaluated Dataset Transaction: {parts[1]}")
                    print(f"  Fraud Prob: {res['fraud_probability']*100:.2f}% | Score: {res['final_risk_score']:.2f} | Decision: {res['decision']}")
                except Exception as ex:
                    print(f"Error evaluating dataset transaction: {ex}")
            elif cmd.lower() == "custom":
                try:
                    amt_str = input("  Amount (INR ₹): ").strip()
                    amt = float(amt_str) if amt_str else 500.0
                    u_id = input("  User ID [user_synth_01]: ").strip() or "user_synth_01"
                    m_id = input("  Merchant ID [merch_synth_01]: ").strip() or "merch_synth_01"
                    unseen_str = input("  Simulate Unseen Merchant (y/N)? ").strip().lower()
                    is_unseen = unseen_str.startswith("y")
                    rapid_str = input("  Rapid Transaction Burst (y/N)? ").strip().lower()
                    rapid = 1.0 if rapid_str.startswith("y") else 0.0

                    payload = {
                        "amount": amt,
                        "user_id": u_id,
                        "merchant_id": m_id,
                        "is_unseen_merchant": is_unseen,
                        "rapid_transaction_flag": rapid,
                        "time_since_last_user_txn_sec": 30.0 if rapid else 3600.0,
                    }
                    res = engine.evaluate_transaction(payload)
                    print(f"\n[EVALUATION RESULT]")
                    print(f"  Calibrated Prob: {res['fraud_probability']*100:.2f}%")
                    print(f"  Risk Score:      {res['final_risk_score']:.2f} / 100")
                    print(f"  Decision:        {res['decision']}")
                    print(f"  Summary:         {res['summary']}")
                except Exception as ex:
                    print(f"Invalid input: {ex}")
            else:
                print(f"Unknown command '{cmd}'. Available: 1-5, custom, dataset, random, quit")
        except (KeyboardInterrupt, EOFError):
            print("\nSession terminated.")
            break


def main():
    parser = argparse.ArgumentParser(
        description="UPI Fraud Detection — Interactive Launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--web", action="store_true", help="Launch interactive Web Studio (default)")
    parser.add_argument("--cli", "-c", action="store_true", help="Launch terminal interactive REPL")
    parser.add_argument("--scenario", "-s", type=int, choices=[1, 2, 3, 4, 5], help="Run a specific calibrated scenario (1-5)")
    parser.add_argument("--samples", type=int, default=None, help="Evaluate N dataset samples and print summary")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Web host interface (default: 127.0.0.1)")
    parser.add_argument("--port", "-p", type=int, default=8080, help="Web port (default: 8080)")

    args = parser.parse_args()

    # If --scenario is specified, run directly
    if args.scenario:
        engine = DemoEngine()
        print_scenario_report(args.scenario, engine)
        return

    # If --cli is specified, launch terminal REPL
    if args.cli:
        engine = DemoEngine()
        run_cli_interactive(engine)
        return

    # If --samples is specified, run batch benchmark
    if args.samples:
        engine = DemoEngine()
        n = min(args.samples, len(engine.all_transaction_ids))
        print(f"\nBenchmarking {n} dataset transactions with Corrected Hybrid GAT & Platt Calibration...")
        latencies = []
        decisions = {"ALLOW": 0, "MFA_REQUIRED": 0, "BLOCK_OR_FLAG": 0}
        for txn_id in engine.all_transaction_ids[:n]:
            res = engine.evaluate_transaction_by_id(txn_id)
            latencies.append(res["detection_latency_ms"])
            decisions[res["decision"]] = decisions.get(res["decision"], 0) + 1

        print("\n" + "=" * 50)
        print("          BENCHMARK SUMMARY")
        print("=" * 50)
        for dec, cnt in decisions.items():
            print(f"  {dec:<14}: {cnt:4d} ({cnt/n*100:5.1f}%)")
        print(f"Mean Inference Latency: {sum(latencies)/len(latencies):.2f} ms")
        print("=" * 50)
        return

    # Default to web studio
    from frontend.app import run_server
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()