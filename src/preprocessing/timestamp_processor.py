"""
Timestamp Processor Module
Converts MM:SS.s relative timestamps into continuous machine-readable seconds
and preserves transaction_time_of_day for temporal feature engineering.
"""

from typing import Dict, Any


def parse_timestamp_to_seconds(ts_str: str) -> float:
    """
    Parses a timestamp in MM:SS.s format to total continuous seconds.

    Args:
        ts_str: String formatted like '18:27.7'

    Returns:
        Total seconds as a float (e.g., 18 * 60 + 27.7 = 1107.7)
    """
    if not ts_str:
        return 0.0
    try:
        parts = ts_str.strip().split(":")
        if len(parts) == 2:
            minutes = float(parts[0])
            seconds = float(parts[1])
            return round(minutes * 60.0 + seconds, 2)
        return float(ts_str)
    except Exception:
        return 0.0


def process_timestamps(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Processes timestamp fields in a single transaction record.

    Args:
        record: Raw transaction dictionary.

    Returns:
        Dictionary with machine-readable timestamp_seconds and typed transaction_time_of_day.
    """
    raw_ts = record.get("timestamp", "")
    seconds = parse_timestamp_to_seconds(raw_ts)
    time_of_day = int(record.get("transaction_time_of_day", 0))

    return {
        "timestamp_raw": raw_ts,
        "timestamp_seconds": seconds,
        "transaction_time_of_day": time_of_day
    }
