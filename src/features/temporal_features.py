"""
Temporal Features Module for UPI Fraud Detection.
Computes cyclical time-of-day encodings, night-time flags, inter-transaction intervals,
and temporal delay indicators with strict leakage prevention.
"""

import math
from typing import Dict, Any, Optional, Tuple


def extract_temporal_features(
    raw: Dict[str, Any],
    last_user_time: Optional[Tuple[int, float]] = None,
    user_txn_count: int = 0
) -> Dict[str, Any]:
    """
    Extracts temporal features for a single transaction.

    Args:
        raw: Clean transaction dictionary.
        last_user_time: Tuple of (prev_hour, prev_seconds) from user's prior transaction, or None if first.
        user_txn_count: Number of prior transactions made by this user.

    Returns:
        Dictionary of temporal features.
    """
    tod = int(raw["transaction_time_of_day"])
    ts_sec = float(raw["timestamp_seconds"])

    # Cyclical Time-of-Day Encodings (so 23:00 and 00:00 are adjacent in feature space)
    tod_sin = round(math.sin(2.0 * math.pi * tod / 24.0), 6)
    tod_cos = round(math.cos(2.0 * math.pi * tod / 24.0), 6)
    is_night = 1 if (tod >= 23 or tod <= 5) else 0

    # Leakage-Safe Time Since Last Transaction
    if last_user_time is not None:
        prev_tod, prev_ts = last_user_time
        hour_diff = (tod - prev_tod) % 24
        delta_sec = hour_diff * 3600.0 + (ts_sec - prev_ts)
        if delta_sec < 0:
            delta_sec += 86400.0
        time_since_last = round(delta_sec, 2)
        is_first_txn = 0
    else:
        time_since_last = -1.0  # Documented sentinel value for first user transaction
        is_first_txn = 1

    return {
        "transaction_time_of_day": tod,
        "time_of_day_sin": tod_sin,
        "time_of_day_cos": tod_cos,
        "is_night_transaction": is_night,
        "time_between_link_click_and_transaction": float(raw["time_between_link_click_and_transaction"]),
        "time_between_otp_generation_and_input": float(raw["time_between_otp_generation_and_input"]),
        "time_pressure_indicators": int(raw["time_pressure_indicators"]),
        "dns_lookup_age": int(raw["dns_lookup_age"]),
        "time_since_last_transaction": time_since_last,
        "is_first_user_transaction": is_first_txn,
        "user_prior_transaction_count": user_txn_count
    }
