"""
Feature Pipeline Module for UPI Fraud Detection.
Coordinates transaction, temporal, and behavioral feature extractors into an end-to-end,
leakage-free feature engineering pipeline.
"""

import os
import csv
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Set

from src.features.transaction_features import extract_transaction_features
from src.features.temporal_features import extract_temporal_features
from src.features.behavioral_features import extract_behavioral_features


FEATURE_DEFINITIONS = [
    # Identifiers
    {"name": "transaction_id", "category": "Identifier", "sources": "transaction_id", "description": "Unique transaction identifier (preserved for graph).", "historical": "No", "level": "Transaction"},
    {"name": "user_id", "category": "Identifier", "sources": "user_id", "description": "User identifier for node building.", "historical": "No", "level": "User"},
    {"name": "merchant_id", "category": "Identifier", "sources": "merchant_id", "description": "Merchant identifier for node building.", "historical": "No", "level": "Merchant"},
    {"name": "device_id", "category": "Identifier", "sources": "device_id", "description": "Device identifier for node building.", "historical": "No", "level": "Device"},
    {"name": "location", "category": "Identifier", "sources": "location", "description": "Location identifier for spatial graph links.", "historical": "No", "level": "Spatial"},
    
    # Transaction Features
    {"name": "amount", "category": "Transaction", "sources": "amount", "description": "Raw transaction amount in INR.", "historical": "No", "level": "Transaction"},
    {"name": "log_amount", "category": "Transaction", "sources": "amount", "description": "Natural log of amount (log1p) for variance stabilization.", "historical": "No", "level": "Transaction"},
    {"name": "transaction_amount_vs_sender_history", "category": "Transaction", "sources": "transaction_amount_vs_sender_history", "description": "Ratio of amount to sender typical amount.", "historical": "No", "level": "Transaction"},
    {"name": "request_amount_roundness", "category": "Transaction", "sources": "request_amount_roundness", "description": "Roundness index of requested transaction amount.", "historical": "No", "level": "Transaction"},
    {"name": "request_acceptance_rate", "category": "Transaction", "sources": "request_acceptance_rate", "description": "Historical request acceptance rate of counterparty.", "historical": "No", "level": "Counterparty"},
    {"name": "request_frequency", "category": "Transaction", "sources": "request_frequency", "description": "Frequency of inbound requests from counterparty.", "historical": "No", "level": "Counterparty"},
    {"name": "time_to_respond_to_request", "category": "Transaction", "sources": "time_to_respond_to_request", "description": "Response delay in seconds to collection requests.", "historical": "No", "level": "Transaction"},
    {"name": "receiver_account_age", "category": "Transaction", "sources": "receiver_account_age", "description": "Age of receiver account in days.", "historical": "No", "level": "Receiver"},
    {"name": "receiver_transaction_history", "category": "Transaction", "sources": "receiver_transaction_history", "description": "Receiver transaction count history.", "historical": "No", "level": "Receiver"},
    {"name": "requester_account_age", "category": "Transaction", "sources": "requester_account_age", "description": "Age of collection requester account.", "historical": "No", "level": "Requester"},
    {"name": "handle_similarity_score", "category": "Transaction", "sources": "handle_similarity_score", "description": "Similarity score between UPI handle and official names.", "historical": "No", "level": "UPI Handle"},
    {"name": "handle_transaction_history", "category": "Transaction", "sources": "handle_transaction_history", "description": "Historical transactions processed on this UPI handle.", "historical": "No", "level": "UPI Handle"},
    {"name": "mcc_food", "category": "Transaction", "sources": "merchant_category_code", "description": "One-hot flag for food merchant category.", "historical": "No", "level": "Merchant"},
    {"name": "mcc_services", "category": "Transaction", "sources": "merchant_category_code", "description": "One-hot flag for services merchant category.", "historical": "No", "level": "Merchant"},
    {"name": "mcc_utilities", "category": "Transaction", "sources": "merchant_category_code", "description": "One-hot flag for utilities merchant category.", "historical": "No", "level": "Merchant"},
    {"name": "mcc_retail", "category": "Transaction", "sources": "merchant_category_code", "description": "One-hot flag for retail merchant category.", "historical": "No", "level": "Merchant"},
    {"name": "mcc_entertainment", "category": "Transaction", "sources": "merchant_category_code", "description": "One-hot flag for entertainment merchant category.", "historical": "No", "level": "Merchant"},
    {"name": "mcc_unknown", "category": "Transaction", "sources": "merchant_category_code", "description": "One-hot flag for unknown merchant category.", "historical": "No", "level": "Merchant"},
    {"name": "session_source_link", "category": "Transaction", "sources": "session_source", "description": "Binary flag for link-initiated transactions (1=link, 0=app).", "historical": "No", "level": "Session"},
    {"name": "pin_entry_pasted", "category": "Transaction", "sources": "pin_entry_method", "description": "Binary flag indicating pasted PIN input.", "historical": "No", "level": "Authentication"},
    {"name": "auth_method_otp", "category": "Transaction", "sources": "authorization_method", "description": "Binary flag indicating OTP authorization (1=otp, 0=pin).", "historical": "No", "level": "Authentication"},
    {"name": "is_collection_request", "category": "Transaction", "sources": "transaction_type", "description": "Binary flag for inbound collect requests.", "historical": "No", "level": "Transaction"},
    {"name": "handle_unverified", "category": "Transaction", "sources": "handle_verification_status", "description": "Binary flag for unverified UPI handles.", "historical": "No", "level": "UPI Handle"},
    {"name": "has_url_referrer", "category": "Transaction", "sources": "url_referrer", "description": "Indicator of external web referrer before payment.", "historical": "No", "level": "Session"},
    {"name": "has_request_description", "category": "Transaction", "sources": "request_description", "description": "Presence indicator of custom request message.", "historical": "No", "level": "Transaction"},
    {"name": "has_urgent_keywords", "category": "Transaction", "sources": "request_description_keywords", "description": "Presence of urgent/social engineering keywords.", "historical": "No", "level": "Transaction"},
    {"name": "handle_typo_squatting", "category": "Transaction", "sources": "handle_typo_analysis", "description": "Indicator of typo-squatting in UPI VPA.", "historical": "No", "level": "UPI Handle"},
    {"name": "handle_registration_recent", "category": "Transaction", "sources": "handle_registration_pattern", "description": "Indicator of recently registered UPI handle.", "historical": "No", "level": "UPI Handle"},
    {"name": "has_business_name_match", "category": "Transaction", "sources": "business_name_match", "description": "Indicator of registered business name match.", "historical": "No", "level": "Merchant"},

    # Temporal Features
    {"name": "transaction_time_of_day", "category": "Temporal", "sources": "transaction_time_of_day", "description": "Hour of day (0 to 23).", "historical": "No", "level": "Transaction"},
    {"name": "time_of_day_sin", "category": "Temporal", "sources": "transaction_time_of_day", "description": "Cyclical sine component of transaction hour.", "historical": "No", "level": "Transaction"},
    {"name": "time_of_day_cos", "category": "Temporal", "sources": "transaction_time_of_day", "description": "Cyclical cosine component of transaction hour.", "historical": "No", "level": "Transaction"},
    {"name": "is_night_transaction", "category": "Temporal", "sources": "transaction_time_of_day", "description": "Indicator for transactions occurring between 23:00 and 05:00.", "historical": "No", "level": "Transaction"},
    {"name": "time_between_link_click_and_transaction", "category": "Temporal", "sources": "time_between_link_click_and_transaction", "description": "Elapsed seconds from link click to checkout.", "historical": "No", "level": "Session"},
    {"name": "time_between_otp_generation_and_input", "category": "Temporal", "sources": "time_between_otp_generation_and_input", "description": "Elapsed seconds from OTP issuance to entry.", "historical": "No", "level": "Authentication"},
    {"name": "time_pressure_indicators", "category": "Temporal", "sources": "time_pressure_indicators", "description": "Aggregated count of urgency signals.", "historical": "No", "level": "Transaction"},
    {"name": "dns_lookup_age", "category": "Temporal", "sources": "dns_lookup_age", "description": "Age of DNS lookup record in seconds.", "historical": "No", "level": "Network"},
    {"name": "time_since_last_transaction", "category": "Temporal", "sources": "timestamp_seconds, time_of_day", "description": "Elapsed seconds since user's previous transaction (-1 for first).", "historical": "Yes", "level": "User"},
    {"name": "is_first_user_transaction", "category": "Temporal", "sources": "user_id sequence", "description": "Indicator if this is the first transaction recorded for user.", "historical": "Yes", "level": "User"},
    {"name": "user_prior_transaction_count", "category": "Temporal", "sources": "user_id sequence", "description": "Count of prior transactions executed by this user.", "historical": "Yes", "level": "User"},

    # Behavioral Features
    {"name": "user_historical_mean_amount", "category": "Behavioral", "sources": "amount", "description": "Mean amount of user's past transactions (leakage-free).", "historical": "Yes", "level": "User"},
    {"name": "user_historical_std_amount", "category": "Behavioral", "sources": "amount", "description": "Standard deviation of user's past amounts (leakage-free).", "historical": "Yes", "level": "User"},
    {"name": "amount_deviation_from_user_mean", "category": "Behavioral", "sources": "amount, user_historical_mean_amount", "description": "Z-score of current amount relative to user past history.", "historical": "Yes", "level": "User"},
    {"name": "amount_to_historical_mean_ratio", "category": "Behavioral", "sources": "amount, user_historical_mean_amount", "description": "Ratio of amount to user historical average amount.", "historical": "Yes", "level": "User"},
    {"name": "rapid_transaction_flag", "category": "Behavioral", "sources": "time_since_last_transaction", "description": "Indicator of transaction within 60s of previous.", "historical": "Yes", "level": "User"},
    {"name": "is_new_device_for_user", "category": "Behavioral", "sources": "device_id, user_seen_devices", "description": "Indicator if device has never been used by user before.", "historical": "Yes", "level": "User-Device"},
    {"name": "user_cumulative_distinct_devices", "category": "Behavioral", "sources": "device_id sequence", "description": "Cumulative unique devices used by user up to now.", "historical": "Yes", "level": "User"},
    {"name": "is_new_location_for_user", "category": "Behavioral", "sources": "location, user_seen_locations", "description": "Indicator if location has never been visited by user before.", "historical": "Yes", "level": "User-Location"},
    {"name": "user_cumulative_distinct_locations", "category": "Behavioral", "sources": "location sequence", "description": "Cumulative unique locations visited by user up to now.", "historical": "Yes", "level": "User"},
    {"name": "is_new_merchant_for_user", "category": "Behavioral", "sources": "merchant_id, user_seen_merchants", "description": "Indicator if merchant has never received payment from user.", "historical": "Yes", "level": "User-Merchant"},
    {"name": "user_cumulative_distinct_merchants", "category": "Behavioral", "sources": "merchant_id sequence", "description": "Cumulative unique merchants transacted with by user.", "historical": "Yes", "level": "User"},

    # Telemetry & Biometrics
    {"name": "session_duration", "category": "Telemetry", "sources": "session_duration", "description": "App session duration in seconds.", "historical": "No", "level": "Session"},
    {"name": "screen_active_time", "category": "Telemetry", "sources": "screen_active_time", "description": "Total device screen active time in seconds.", "historical": "No", "level": "Device"},
    {"name": "background_data_usage", "category": "Telemetry", "sources": "background_data_usage", "description": "Volume of background data consumed during session.", "historical": "No", "level": "Device"},
    {"name": "authentication_attempts", "category": "Telemetry", "sources": "authentication_attempts", "description": "Number of authentication trials for this transaction.", "historical": "No", "level": "Authentication"},
    {"name": "authentication_attempt_count", "category": "Telemetry", "sources": "authentication_attempt_count", "description": "Cumulative failed authentication attempts.", "historical": "No", "level": "Authentication"},
    {"name": "pin_entry_speed", "category": "Biometrics", "sources": "pin_entry_speed", "description": "Speed metric for PIN key entry.", "historical": "No", "level": "Biometrics"},
    {"name": "keyboard_input_speed", "category": "Biometrics", "sources": "keyboard_input_speed", "description": "Typing cadence and keystroke velocity.", "historical": "No", "level": "Biometrics"},
    {"name": "input_timing_consistency", "category": "Biometrics", "sources": "input_timing_consistency", "description": "Variance/consistency of user keystroke timings.", "historical": "No", "level": "Biometrics"},
    {"name": "input_pause_patterns", "category": "Biometrics", "sources": "input_pause_patterns", "description": "Inter-keystroke hesitation/pause profile.", "historical": "No", "level": "Biometrics"},
    {"name": "app_switching_frequency", "category": "Telemetry", "sources": "app_switching_frequency", "description": "Number of app-switch events during payment flow.", "historical": "No", "level": "Device"},
    {"name": "otp_request_frequency", "category": "Telemetry", "sources": "otp_request_frequency", "description": "Frequency of OTP resend requests.", "historical": "No", "level": "Authentication"},
    {"name": "otp_request_device_consistency", "category": "Telemetry", "sources": "otp_request_device_consistency", "description": "Consistency of device receiving OTP vs initiating payment.", "historical": "No", "level": "Device"},
    {"name": "transaction_velocity", "category": "Telemetry", "sources": "transaction_velocity", "description": "Instantaneous transaction frequency score.", "historical": "No", "level": "User"},
    {"name": "failed_transaction_count", "category": "Telemetry", "sources": "failed_transaction_count", "description": "Count of recently failed transactions.", "historical": "No", "level": "User"},
    {"name": "unusual_device_flag", "category": "Security", "sources": "unusual_device_flag", "description": "Hardware/device anomaly detector flag.", "historical": "No", "level": "Device"},
    {"name": "unusual_ip_flag", "category": "Security", "sources": "unusual_ip_flag", "description": "IP subnet/VPN anomaly flag.", "historical": "No", "level": "Network"},
    {"name": "unusual_location_flag", "category": "Security", "sources": "unusual_location_flag", "description": "Geolocation velocity anomaly flag.", "historical": "No", "level": "Spatial"},
    {"name": "unusual_transaction_amount_flag", "category": "Security", "sources": "unusual_transaction_amount_flag", "description": "Heuristic amount anomaly flag.", "historical": "No", "level": "Transaction"},
    {"name": "geographic_disparity", "category": "Security", "sources": "geographic_disparity", "description": "Disparity distance in km between user location and device GPS.", "historical": "No", "level": "Spatial"},
    {"name": "geographic_location_vs_ip", "category": "Security", "sources": "geographic_location_vs_ip", "description": "Disparity distance in km between IP location and user.", "historical": "No", "level": "Spatial"},
    {"name": "screen_mirroring_installed", "category": "Security", "sources": "recent_app_installs", "description": "Presence of screen mirroring utility on device.", "historical": "No", "level": "Device"},
    {"name": "critical_permissions_granted", "category": "Security", "sources": "permissions_granted", "description": "High-risk permissions (camera, screen capture) granted.", "historical": "No", "level": "Device"},
    {"name": "screen_sharing_detected", "category": "Security", "sources": "recognized_screen_sharing_apps", "description": "Active screen sharing app detected during transaction.", "historical": "No", "level": "Device"},
    {"name": "handle_to_description_consistency", "category": "Security", "sources": "handle_to_description_consistency", "description": "Consistency score between UPI handle and transfer description.", "historical": "No", "level": "UPI Handle"},

    # Target
    {"name": "is_fraud", "category": "Target", "sources": "is_fraud", "description": "Ground truth binary fraud label (0=legitimate, 1=fraud).", "historical": "No", "level": "Target"}
]


def run_feature_pipeline(
    input_path: str = "data/processed/transactions_clean.csv",
    output_path: str = "data/processed/transaction_features.csv",
    dict_path: str = "data/processed/feature_dictionary.csv"
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Executes the complete leakage-safe feature engineering pipeline.

    Args:
        input_path: Path to clean transactions CSV.
        output_path: Destination path for engineered features CSV.
        dict_path: Destination path for feature documentation dictionary.

    Returns:
        Tuple of (engineered_records, summary_stats_dict)
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input clean transactions not found at: {input_path}")

    with open(input_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        clean_records = list(reader)

    # State tracking per user for leakage-safe historical calculations
    user_last_time: Dict[str, Tuple[int, float]] = {}
    user_amount_history: Dict[str, List[float]] = defaultdict(list)
    user_seen_devices: Dict[str, Set[str]] = defaultdict(set)
    user_seen_locations: Dict[str, Set[str]] = defaultdict(set)
    user_seen_merchants: Dict[str, Set[str]] = defaultdict(set)
    user_txn_count: Dict[str, int] = defaultdict(int)

    features_list: List[Dict[str, Any]] = []

    for r in clean_records:
        u = r["user_id"]
        amt = float(r["amount"])
        tod = int(r["transaction_time_of_day"])
        ts_sec = float(r["timestamp_seconds"])
        dev = r["device_id"]
        loc = r["location"]
        mch = r["merchant_id"]

        # 1. Graph Entity Identifiers (Preserved)
        row_feat: Dict[str, Any] = {
            "transaction_id": r["transaction_id"],
            "user_id": u,
            "merchant_id": mch,
            "device_id": dev,
            "location": loc
        }

        # 2. Transaction Features
        txn_feats = extract_transaction_features(r)
        row_feat.update(txn_feats)

        # 3. Temporal Features (Leakage-Safe)
        temp_feats = extract_temporal_features(
            raw=r,
            last_user_time=user_last_time.get(u),
            user_txn_count=user_txn_count[u]
        )
        row_feat.update(temp_feats)

        # 4. Behavioral Features (Leakage-Safe)
        time_since = temp_feats["time_since_last_transaction"]
        beh_feats = extract_behavioral_features(
            raw=r,
            past_amounts=user_amount_history[u],
            seen_devices=user_seen_devices[u],
            seen_locations=user_seen_locations[u],
            seen_merchants=user_seen_merchants[u],
            time_since_last=time_since
        )
        row_feat.update(beh_feats)

        # 5. Target Label
        row_feat["is_fraud"] = int(r["is_fraud"])

        # Update historical state AFTER feature computation to ensure strict leakage prevention
        user_last_time[u] = (tod, ts_sec)
        user_amount_history[u].append(amt)
        user_seen_devices[u].add(dev)
        user_seen_locations[u].add(loc)
        user_seen_merchants[u].add(mch)
        user_txn_count[u] += 1

        features_list.append(row_feat)

    # Save transaction_features.csv
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = list(features_list[0].keys())
    with open(output_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(features_list)

    # Save feature_dictionary.csv
    os.makedirs(os.path.dirname(dict_path), exist_ok=True)
    with open(dict_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "category", "sources", "description", "historical", "level"])
        writer.writeheader()
        writer.writerows(FEATURE_DEFINITIONS)

    stats = {
        "total_rows": len(features_list),
        "total_columns": len(fieldnames),
        "identifier_columns": 5,
        "target_columns": 1,
        "predictive_features": len(fieldnames) - 6,
        "feature_dictionary_entries": len(FEATURE_DEFINITIONS),
        "output_path": output_path,
        "dictionary_path": dict_path
    }

    return features_list, stats
