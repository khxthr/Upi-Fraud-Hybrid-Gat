"""
Feature Normalizer Module for UPI Fraud Detection
Provides modular scaling statistics (StandardScaler / RobustScaler) for downstream model consumption.
"""

from typing import List, Dict, Any, Tuple
import math


class FeatureScaler:
    """
    Computes and applies standard z-score normalization (mean, standard deviation)
    to numerical feature subsets on demand without altering raw datasets.
    """

    def __init__(self, continuous_columns: List[str] = None):
        self.continuous_columns = continuous_columns or [
            "amount",
            "session_duration",
            "receiver_account_age",
            "receiver_transaction_history",
            "transaction_amount_vs_sender_history",
            "geographic_disparity",
            "time_between_link_click_and_transaction",
            "input_timing_consistency",
            "keyboard_input_speed",
            "input_pause_patterns",
            "screen_active_time",
            "geographic_location_vs_ip",
            "background_data_usage",
            "time_between_otp_generation_and_input",
            "pin_entry_speed",
            "request_amount_roundness",
            "request_acceptance_rate",
            "time_to_respond_to_request",
            "handle_similarity_score",
            "timestamp_seconds"
        ]
        self.stats: Dict[str, Dict[str, float]] = {}

    def fit(self, records: List[Dict[str, Any]]) -> "FeatureScaler":
        """Computes mean and standard deviation for configured continuous columns."""
        n = len(records)
        if n == 0:
            return self

        for col in self.continuous_columns:
            values = [float(r.get(col, 0.0)) for r in records]
            mean_val = sum(values) / n
            variance = sum((x - mean_val) ** 2 for x in values) / max(n - 1, 1)
            std_val = math.sqrt(variance) if variance > 1e-9 else 1.0
            self.stats[col] = {"mean": round(mean_val, 6), "std": round(std_val, 6)}

        return self

    def transform_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Transforms a single record's continuous numerical columns using fitted statistics."""
        scaled = dict(record)
        for col, stat in self.stats.items():
            if col in scaled:
                scaled[col] = round((float(scaled[col]) - stat["mean"]) / stat["std"], 6)
        return scaled

    def transform(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Transforms a list of records using fitted statistics."""
        return [self.transform_record(r) for r in records]
