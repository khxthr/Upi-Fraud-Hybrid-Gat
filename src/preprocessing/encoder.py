"""
Categorical and Feature Encoding Module for UPI Fraud Detection.
Standardizes categorical features, list-like telemetry strings, and high-missing indicators
into consistent, model-compatible binary and one-hot representations without arbitrary integer ordering.
"""

from typing import Dict, Any


def encode_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Encodes categorical features and behavioral telemetry into structured numeric representations.

    Args:
        raw: Single transaction dictionary from raw CSV.

    Returns:
        Dictionary of encoded features.
    """
    encoded: Dict[str, Any] = {}

    # Merchant Category Code (One-Hot Encoding across the 6 standard categories)
    mcc = str(raw.get("merchant_category_code", "")).lower().strip()
    encoded["mcc_food"] = 1 if mcc == "food" else 0
    encoded["mcc_services"] = 1 if mcc == "services" else 0
    encoded["mcc_utilities"] = 1 if mcc == "utilities" else 0
    encoded["mcc_retail"] = 1 if mcc == "retail" else 0
    encoded["mcc_entertainment"] = 1 if mcc == "entertainment" else 0
    encoded["mcc_unknown"] = 1 if (mcc == "unknown" or mcc not in ["food", "services", "utilities", "retail", "entertainment"]) else 0

    # Binary Categorical Encodings
    session_src = str(raw.get("session_source", "")).lower().strip()
    encoded["session_source_link"] = 1 if session_src == "link" else 0

    pin_method = str(raw.get("pin_entry_method", "")).lower().strip()
    encoded["pin_entry_pasted"] = 1 if pin_method == "pasted" else 0

    auth_method = str(raw.get("authorization_method", "")).lower().strip()
    encoded["auth_method_otp"] = 1 if auth_method == "otp" else 0

    txn_type = str(raw.get("transaction_type", "")).lower().strip()
    encoded["is_collection_request"] = 1 if txn_type == "collection_request" else 0

    handle_status = str(raw.get("handle_verification_status", "")).lower().strip()
    encoded["handle_unverified"] = 1 if handle_status == "unverified" else 0

    # List-like Telemetry Encodings
    app_installs = str(raw.get("recent_app_installs", "")).lower()
    encoded["screen_mirroring_installed"] = 1 if "screen_mirroring" in app_installs else 0

    perms = str(raw.get("permissions_granted", "")).lower()
    encoded["critical_permissions_granted"] = 1 if ("camera" in perms or "screen_capture" in perms) else 0

    screen_share = str(raw.get("recognized_screen_sharing_apps", "")).lower()
    encoded["screen_sharing_detected"] = 1 if "screen_mirroring" in screen_share else 0

    # High-Missing Fields converted into Clean Structural Presence / Anomaly Indicators
    url_ref = str(raw.get("url_referrer", "")).strip().lower()
    encoded["has_url_referrer"] = 1 if (url_ref != "" and url_ref != "none") else 0

    req_desc = str(raw.get("request_description", "")).strip().lower()
    encoded["has_request_description"] = 1 if (req_desc != "" and req_desc != "none") else 0

    req_kw = str(raw.get("request_description_keywords", "")).lower()
    encoded["has_urgent_keywords"] = 1 if "urgent" in req_kw else 0

    typo = str(raw.get("handle_typo_analysis", "")).lower()
    encoded["handle_typo_squatting"] = 1 if "typo_squatting" in typo else 0

    reg_pat = str(raw.get("handle_registration_pattern", "")).lower()
    encoded["handle_registration_recent"] = 1 if "recent" in reg_pat else 0

    biz_match = str(raw.get("business_name_match", "")).strip().lower()
    encoded["has_business_name_match"] = 1 if (biz_match != "" and biz_match != "none") else 0

    return encoded
