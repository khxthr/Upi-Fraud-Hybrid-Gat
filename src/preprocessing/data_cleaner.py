"""
Data Cleaner Module for UPI Fraud Detection
Cleans records, casts numerical types, removes zero-variance fields, and preserves graph entities.
"""

from typing import List, Dict, Any, Tuple
from src.preprocessing.timestamp_processor import process_timestamps
from src.preprocessing.encoder import encode_record


# Zero-variance columns removed because they contain 100% constant / uninformative values
COLUMNS_TO_REMOVE = [
    "social_media_presence",           # 100% 'none'
    "relationship_to_requester",       # 100% 'unknown'
    "upi_handle_age",                  # 100% 0
    "handle_contains_official_terms"   # 100% 0
]


def clean_single_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Cleans, casts, and transforms a single raw transaction record into a structured dictionary.

    Args:
        raw: Raw transaction record dictionary.

    Returns:
        Cleaned transaction record dictionary.
    """
    clean: Dict[str, Any] = {}

    # 1. Graph Entity Identifiers (Preserved for Graph Builder, not encoded as continuous features)
    clean["transaction_id"] = str(raw["transaction_id"])
    clean["user_id"] = str(raw["user_id"])
    clean["merchant_id"] = str(raw["merchant_id"])
    clean["device_id"] = str(raw["device_id"])
    clean["ip_address"] = str(raw["ip_address"])
    clean["location"] = str(raw["location"])

    # 2. Timestamp Processing
    ts_info = process_timestamps(raw)
    clean.update(ts_info)

    # 3. Continuous Numerical Features (validated and typed to float)
    continuous_numeric_fields = [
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
        "handle_similarity_score"
    ]
    for field in continuous_numeric_fields:
        val = raw.get(field, 0.0)
        try:
            clean[field] = float(val) if (val is not None and val != "") else 0.0
        except (ValueError, TypeError):
            clean[field] = 0.0

    # 4. Discrete Counts & Ordinal Features (typed to int)
    discrete_fields = [
        "authentication_attempts",
        "authentication_attempt_count",
        "dns_lookup_age",
        "app_switching_frequency",
        "otp_request_frequency",
        "transaction_velocity",
        "failed_transaction_count",
        "request_frequency",
        "time_pressure_indicators",
        "requester_account_age",
        "handle_transaction_history"
    ]
    for field in discrete_fields:
        val = raw.get(field, 0)
        try:
            clean[field] = int(float(val)) if (val is not None and val != "") else 0
        except (ValueError, TypeError):
            clean[field] = 0

    # 5. Existing Binary Flags (typed to int 0/1)
    binary_fields = [
        "unusual_device_flag",
        "unusual_ip_flag",
        "unusual_location_flag",
        "unusual_transaction_amount_flag",
        "otp_request_device_consistency",
        "handle_to_description_consistency"
    ]
    for field in binary_fields:
        val = raw.get(field, 0)
        try:
            clean[field] = 1 if int(float(val)) == 1 else 0
        except (ValueError, TypeError):
            clean[field] = 0

    # 6. Categorical & Telemetry Encodings
    encoded_features = encode_record(raw)
    clean.update(encoded_features)

    # 7. Target Label
    clean["is_fraud"] = 1 if int(float(raw.get("is_fraud", 0))) == 1 else 0

    return clean


def clean_transactions(raw_records: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Cleans a collection of raw transaction records and performs integrity checks.

    Args:
        raw_records: List of raw transaction records.

    Returns:
        Tuple of (cleaned_records, cleaning_stats_dict)
    """
    seen_ids = set()
    cleaned_records = []
    duplicate_count = 0

    for record in raw_records:
        tid = record.get("transaction_id")
        if tid in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(tid)
        cleaned_records.append(clean_single_record(record))

    stats = {
        "raw_rows": len(raw_records),
        "cleaned_rows": len(cleaned_records),
        "duplicates_found": duplicate_count,
        "duplicates_removed": duplicate_count,
        "columns_removed": COLUMNS_TO_REMOVE
    }

    return cleaned_records, stats
