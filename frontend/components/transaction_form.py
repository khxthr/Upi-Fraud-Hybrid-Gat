"""
Transaction Form component for parsing and validating synthetic UPI transactions.
Provides schema validation, sensible defaults, and transformation into the engine feature format.
"""

from typing import Dict, Any, Tuple, Optional
import math
import time


class TransactionFormParser:
    """Validates and parses raw synthetic transaction inputs into standard payloads."""

    REQUIRED_FIELDS = ["amount", "user_id", "merchant_id"]

    @classmethod
    def validate_and_parse(cls, data: Dict[str, Any]) -> Tuple[bool, Optional[str], Dict[str, Any]]:
        """
        Validates input fields and returns (is_valid, error_message, parsed_payload).
        """
        if not isinstance(data, dict):
            return False, "Input payload must be a JSON dictionary.", {}

        # Validate amount
        if "amount" not in data or data["amount"] is None:
            return False, "Missing required field: 'amount'.", {}

        try:
            amount = float(data["amount"])
            if amount < 0:
                return False, "Transaction amount cannot be negative.", {}
            if math.isnan(amount) or math.isinf(amount):
                return False, "Transaction amount must be a finite number.", {}
        except (ValueError, TypeError):
            return False, f"Invalid transaction amount: '{data.get('amount')}'. Must be numeric.", {}

        # Validate user_id
        user_id = str(data.get("user_id", "user_synthetic_001")).strip()
        if not user_id:
            return False, "User ID cannot be empty.", {}

        # Validate merchant_id
        merchant_id = str(data.get("merchant_id", "merch_synthetic_001")).strip()
        if not merchant_id:
            return False, "Merchant ID cannot be empty.", {}

        # Device ID & Location
        device_id = str(data.get("device_id", "dev_synthetic_001")).strip() or "dev_synthetic_001"
        location = str(data.get("location", "Mumbai, IN")).strip() or "Mumbai, IN"
        transaction_type = str(data.get("transaction_type", "P2M")).strip() or "P2M"

        # Cold-start merchant flag
        is_unseen_merchant = bool(data.get("is_unseen_merchant", False))

        # Velocity and behavioral flags
        raw_velocity = data.get("transaction_velocity", data.get("user_txn_velocity_1h", 1))
        try:
            velocity_1h = int(raw_velocity)
            velocity_1h = max(0, velocity_1h)
        except (ValueError, TypeError):
            velocity_1h = 1

        try:
            velocity_24h = int(data.get("user_txn_velocity_24h", 2))
            velocity_24h = max(0, velocity_24h)
        except (ValueError, TypeError):
            velocity_24h = 2

        raw_time_since = data.get("time_since_last_transaction", data.get("time_since_last_user_txn_sec", 3600.0))
        try:
            time_since_last_sec = float(raw_time_since)
            time_since_last_sec = max(0.0, time_since_last_sec)
        except (ValueError, TypeError):
            time_since_last_sec = 3600.0

        # Behavioral & Security flags
        rapid_flag_val = data.get("rapid_transaction_flag")
        if rapid_flag_val is not None:
            rapid_transaction_flag = float(rapid_flag_val)
        else:
            rapid_transaction_flag = 1.0 if (0.0 <= time_since_last_sec < 60.0) else 0.0

        odd_hours_flag = float(data.get("is_night_transaction", data.get("odd_hours_flag", 0.0)))
        device_switch_flag = float(data.get("is_new_device_for_user", data.get("device_switch_flag", 0.0)))
        sim_swap_flag = float(data.get("unusual_device_flag", data.get("sim_swap_flag", 0.0)))
        vpn_proxy_flag = float(data.get("unusual_ip_flag", data.get("vpn_proxy_flag", 0.0)))
        is_collect_request = float(data.get("is_collection_request", data.get("is_collect_request", 1.0 if transaction_type == "COLLECT" else 0.0)))
        high_risk_mcc_flag = float(data.get("high_risk_mcc_flag", 0.0))

        geo_disp = float(data.get("geographic_disparity", data.get("geographic_disparity_km", 0.0)))
        geo_ip_disp = float(data.get("geographic_location_vs_ip", data.get("geographic_disparity_km", geo_disp)))

        raw_tid = data.get("transaction_id")
        tid = str(raw_tid).strip() if (raw_tid and str(raw_tid).strip() != "SYNTH-TXN-PREVIEW") else f"TXN-UPI-{int(time.time()*1000)%10000000:07d}"

        # Structured parsed dictionary - copy all caller inputs first to avoid silently dropping valid features
        parsed = dict(data)
        parsed.update({
            "transaction_id": tid,
            "amount": amount,
            "user_id": user_id,
            "merchant_id": merchant_id,
            "device_id": device_id,
            "location": location,
            "transaction_type": transaction_type,
            "is_unseen_merchant": is_unseen_merchant,
            # Frontend form names (preserved for backward compatibility)
            "user_txn_velocity_1h": velocity_1h,
            "user_txn_velocity_24h": velocity_24h,
            "time_since_last_user_txn_sec": time_since_last_sec,
            "odd_hours_flag": odd_hours_flag,
            "device_switch_flag": device_switch_flag,
            "sim_swap_flag": sim_swap_flag,
            "vpn_proxy_flag": vpn_proxy_flag,
            "is_collect_request": is_collect_request,
            "high_risk_mcc_flag": high_risk_mcc_flag,
            # Canonical model & risk engine feature names
            "transaction_velocity": float(velocity_1h),
            "time_since_last_transaction": float(time_since_last_sec),
            "rapid_transaction_flag": float(rapid_transaction_flag),
            "is_night_transaction": float(odd_hours_flag),
            "is_new_device_for_user": float(device_switch_flag),
            "unusual_device_flag": float(sim_swap_flag),
            "unusual_ip_flag": float(vpn_proxy_flag),
            "is_collection_request": float(is_collect_request),
            "geographic_disparity": float(geo_disp),
            "geographic_location_vs_ip": float(geo_ip_disp),
            "timestamp_seconds": float(data.get("timestamp_seconds", 1600000000.0)),
        })

        # STRICT ZERO-LEAKAGE: remove any explicit is_fraud key
        if "is_fraud" in parsed:
            del parsed["is_fraud"]

        return True, None, parsed
