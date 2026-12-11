#!/usr/bin/env python3
"""
Web Demonstration Server for UPI Fraud Detection Framework.
Zero external web-framework dependencies: runs via Python's standard library http.server.

Provides:
- Interactive HTML/CSS/JS Dashboard with clean styling
- Dynamic SVG Risk Gauge and interactive component breakdown
- REST API: /api/detect, /api/scenarios, /api/health
- Integration with Corrected Hybrid GAT, validation-fitted Platt calibration, and Risk Engine
- Explicit Cold-Start Merchant notices and offline demo disclaimers
"""

import sys
import os
import json
import time
import argparse
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from typing import Dict, Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.demo.demo_engine import DemoEngine
from frontend.components.transaction_form import TransactionFormParser
from frontend.components.risk_display import RiskDisplayFormatter
from frontend.components.explanation_view import ExplanationViewFormatter
from frontend.components.graph_view import GraphViewFormatter
from frontend.components.monitoring_dashboard import MonitoringDashboardFormatter


class DemoHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler providing REST endpoints and static file serving."""

    engine: DemoEngine = None  # Class-level engine singleton
    evaluation_history = []  # Session transaction evaluation history

    @classmethod
    def get_engine(cls) -> DemoEngine:
        if cls.engine is None:
            bundle_path = PROJECT_ROOT / "models/deployed/hybrid_gat_frozen_43_bundle.pt"
            model_path = str(bundle_path) if bundle_path.exists() else None
            cls.engine = DemoEngine(model_path=model_path)
        return cls.engine

    def __init__(self, *args, **kwargs):
        static_dir = PROJECT_ROOT / "frontend" / "static"
        super().__init__(*args, directory=str(static_dir), **kwargs)

    def end_headers(self):
        # Add basic security & cache headers
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        # API Routes
        if self.path == "/api/health":
            self._handle_health()
        elif self.path == "/api/scenarios":
            self._handle_scenarios()
        elif self.path == "/api/history":
            self._handle_history()
        elif self.path == "/" or self.path.startswith("/?"):
            self.path = "/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/detect":
            self._handle_detect()
        else:
            self.send_error(404, "Endpoint not found.")

    def _send_json(self, status_code: int, data: Dict[str, Any]):
        body = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle_health(self):
        metadata = MonitoringDashboardFormatter.get_system_metadata(self.get_engine())
        self._send_json(200, metadata)

    def _handle_history(self):
        self._send_json(200, {"status": "success", "history": self.evaluation_history})

    def _handle_scenarios(self):
        scenarios_dict = self.get_engine().get_preset_scenarios()
        scenarios_list = []
        for sc_id, sc in scenarios_dict.items():
            scenarios_list.append({
                "id": sc_id,
                "name": sc.get("title", sc_id),
                "description": sc.get("description", ""),
                "expected_decision": sc.get("expected_decision", "ALLOW"),
                "payload": sc.get("transaction", {}),
            })
        self._send_json(200, {"status": "success", "scenarios": scenarios_list})

    def _handle_detect(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            if content_length <= 0:
                self._send_json(400, {"status": "error", "message": "Empty request body."})
                return

            raw_body = self.rfile.read(content_length).decode("utf-8")
            try:
                payload = json.loads(raw_body)
            except json.JSONDecodeError as jde:
                self._send_json(400, {"status": "error", "message": f"Malformed JSON: {str(jde)}"})
                return

            # Form parsing and validation
            is_valid, err_msg, parsed_txn = TransactionFormParser.validate_and_parse(payload)
            if not is_valid:
                self._send_json(400, {"status": "error", "message": err_msg})
                return

            # Execute Model & Risk Engine
            t_start = time.perf_counter()
            result = self.get_engine().evaluate_transaction(parsed_txn)
            t_end = time.perf_counter()

            # Format enriched presentation payload
            badge = RiskDisplayFormatter.get_decision_badge(result["decision"], result["risk_level"])
            component_breakdown = RiskDisplayFormatter.format_component_breakdown(result.get("component_scores", {}))
            explanation_data = ExplanationViewFormatter.format_explanation(result)
            graph_context = GraphViewFormatter.format_graph_context(
                result.get("graph_context", {}),
                is_unseen_merchant=result.get("is_unseen_merchant", False)
            )

            response_data = {
                "status": "success",
                "transaction": parsed_txn,
                "prediction": result,
                "display": {
                    "badge": badge,
                    "component_breakdown": component_breakdown,
                    "explanation": explanation_data,
                    "graph_context": graph_context,
                },
                "server_processing_time_ms": round((t_end - t_start) * 1000.0, 2),
                "disclaimer": (
                    "⚠️ DEMO ENVIRONMENT ONLY: Transaction evaluated offline. "
                    "Not connected to live payment rails. No production certification implied."
                ),
            }
            # Record in session evaluation history with dual canonical/alias keys
            t_id = result.get("transaction_id") or f"TXN-{int(time.time()*1000)%1000000:06d}"
            history_entry = {
                "transaction_id": t_id,
                "txn_id": t_id,
                "timestamp": time.strftime("%H:%M:%S"),
                "amount": float(parsed_txn.get("amount", 0.0)),
                "transaction_type": parsed_txn.get("transaction_type", "P2M"),
                "type": parsed_txn.get("transaction_type", "P2M"),
                "user_id": str(parsed_txn.get("user_id", "user")),
                "sender": str(parsed_txn.get("user_id", "user")),
                "merchant_id": str(parsed_txn.get("merchant_id", "merchant")),
                "recipient": str(parsed_txn.get("merchant_id", "merchant")),
                "risk_score": float(result.get("final_risk_score", 0.0)),
                "score": float(result.get("final_risk_score", 0.0)),
                "fraud_probability": float(result.get("fraud_probability", 0.0)),
                "prob": float(result.get("fraud_probability", 0.0)),
                "decision": str(result.get("decision", "ALLOW")),
                "risk_level": str(result.get("risk_level", "LOW")),
                "is_unseen_merchant": bool(result.get("is_unseen_merchant", False)),
                "latency_ms": float(result.get("detection_latency_ms", 0.0)),
                "payload": parsed_txn,
            }
            self.evaluation_history.insert(0, history_entry)
            if len(self.evaluation_history) > 100:
                self.evaluation_history.pop()

            self._send_json(200, response_data)

        except Exception as e:
            self._send_json(500, {
                "status": "error",
                "message": f"Engine execution error: {str(e)}",
            })


def run_server(host: str = "127.0.0.1", port: int = 8080):
    """Starts the ThreadingHTTPServer with initialized DemoEngine."""
    print(f"[*] Initializing DemoEngine on {host}:{port}...")
    bundle_path = PROJECT_ROOT / "models/deployed/hybrid_gat_frozen_43_bundle.pt"
    model_path = str(bundle_path) if bundle_path.exists() else None
    print(f"[*] Serving with clean 43-feature deployment bundle: {model_path}")
    engine = DemoEngine(model_path=model_path)
    DemoHandler.engine = engine

    server_address = (host, port)
    httpd = ThreadingHTTPServer(server_address, DemoHandler)
    url = f"http://{host}:{port}/"
    print(f"[✓] UPI Fraud Detection Demo Server running at:")
    print(f"    {url}")
    print(f"[*] Press Ctrl+C to terminate.")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Shutting down server gracefully...")
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UPI Fraud Detection Demo Web Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080)")
    args = parser.parse_args()

    run_server(host=args.host, port=args.port)
