"""
Behavioral Features Module for UPI Fraud Detection.
Computes user-level historical deviations, rapid transaction bursts, device/location anomaly tracking,
and telemetry/biometric dynamics with strict leakage prevention.
"""

import math
from typing import Dict, Any, List, Set


def extract_behavioral_features(
    raw: Dict[str, Any],
    past_amounts: List[float],
    seen_devices: Set[str],
    seen_locations: Set[str],
    seen_merchants: Set[str],
    time_since_last: float
) -> Dict[str, Any]:
    """
    Extracts behavioral and historical profile features for a single transaction.

    Args:
        raw: Clean transaction dictionary.
        past_amounts: List of user's transaction amounts prior to this transaction.
        seen_devices: Set of device_ids used by the user prior to this transaction.
        seen_locations: Set of locations visited by the user prior to this transaction.
        seen_merchants: Set of merchant_ids visited by the user prior to this transaction.
        time_since_last: Elapsed seconds since user's previous transaction.

    Returns:
        Dictionary of behavioral features.
    """
    amt = float(raw["amount"])
    dev = raw["device_id"]
    loc = raw["location"]
    mch = raw["merchant_id"]

    # 1. Historical Amount Profiling & Z-Score Deviation (Leakage-Safe)
    n_past = len(past_amounts)
    if n_past > 0:
        hist_mean = sum(past_amounts) / n_past
        if n_past >= 2:
            hist_var = sum((x - hist_mean) ** 2 for x in past_amounts) / (n_past - 1)
            hist_std = math.sqrt(hist_var)
        else:
            hist_std = 0.0
            
        # Z-score deviation computed only when at least 2 historical samples and non-zero std exist
        if hist_std > 1e-2:
            amount_dev = round((amt - hist_mean) / hist_std, 4)
        else:
            amount_dev = 0.0

        amount_ratio = round(amt / max(hist_mean, 1e-2), 4)
    else:
        hist_mean = amt
        hist_std = 0.0
        amount_dev = 0.0
        amount_ratio = 1.0

    # 2. Rapid Transaction Burst Indicator (Transactions within 60 seconds)
    rapid_flag = 1 if (time_since_last >= 0.0 and time_since_last < 60.0) else 0

    # 3. Device Behavioral Novelty & Diversity
    is_new_device = 1 if (len(seen_devices) > 0 and dev not in seen_devices) else 0
    cum_devices = len(seen_devices) + (1 if dev not in seen_devices else 0)

    # 4. Location Behavioral Novelty & Diversity
    is_new_location = 1 if (len(seen_locations) > 0 and loc not in seen_locations) else 0
    cum_locations = len(seen_locations) + (1 if loc not in seen_locations else 0)

    # 5. Merchant Novelty & Diversity
    is_new_merchant = 1 if (len(seen_merchants) > 0 and mch not in seen_merchants) else 0
    cum_merchants = len(seen_merchants) + (1 if mch not in seen_merchants else 0)

    # 6. Biometric, Session & Hardware Telemetry (Preserved & Cleaned)
    return {
        # Historical Profile Metrics
        "user_historical_mean_amount": round(hist_mean, 2),
        "user_historical_std_amount": round(hist_std, 2),
        "amount_deviation_from_user_mean": amount_dev,
        "amount_to_historical_mean_ratio": amount_ratio,
        "rapid_transaction_flag": rapid_flag,
        
        # Entity Behavioral Novelty
        "is_new_device_for_user": is_new_device,
        "user_cumulative_distinct_devices": cum_devices,
        "is_new_location_for_user": is_new_location,
        "user_cumulative_distinct_locations": cum_locations,
        "is_new_merchant_for_user": is_new_merchant,
        "user_cumulative_distinct_merchants": cum_merchants,
        
        # Session & In-App Dynamics
        "session_duration": float(raw["session_duration"]),
        "screen_active_time": float(raw["screen_active_time"]),
        "background_data_usage": float(raw["background_data_usage"]),
        "authentication_attempts": int(raw["authentication_attempts"]),
        "authentication_attempt_count": int(raw["authentication_attempt_count"]),
        "pin_entry_speed": float(raw["pin_entry_speed"]),
        "keyboard_input_speed": float(raw["keyboard_input_speed"]),
        "input_timing_consistency": float(raw["input_timing_consistency"]),
        "input_pause_patterns": float(raw["input_pause_patterns"]),
        "app_switching_frequency": int(raw["app_switching_frequency"]),
        
        # Security & Velocity Indicators
        "otp_request_frequency": int(raw["otp_request_frequency"]),
        "otp_request_device_consistency": int(raw["otp_request_device_consistency"]),
        "transaction_velocity": int(raw["transaction_velocity"]),
        "failed_transaction_count": int(raw["failed_transaction_count"]),
        "unusual_device_flag": int(raw["unusual_device_flag"]),
        "unusual_ip_flag": int(raw["unusual_ip_flag"]),
        "unusual_location_flag": int(raw["unusual_location_flag"]),
        "unusual_transaction_amount_flag": int(raw["unusual_transaction_amount_flag"]),
        "geographic_disparity": float(raw["geographic_disparity"]),
        "geographic_location_vs_ip": float(raw["geographic_location_vs_ip"]),
        "screen_mirroring_installed": int(raw["screen_mirroring_installed"]),
        "critical_permissions_granted": int(raw["critical_permissions_granted"]),
        "screen_sharing_detected": int(raw["screen_sharing_detected"]),
        "handle_to_description_consistency": int(raw["handle_to_description_consistency"])
    }
