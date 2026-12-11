"""
Transaction Features Module for UPI Fraud Detection.
Extracts transaction-level monetary, categorical, authorization, and counterparty features.
"""

import math
from typing import Dict, Any


def extract_transaction_features(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extracts transaction-level features from a clean transaction record.

    Args:
        raw: Clean transaction dictionary.

    Returns:
        Dictionary of extracted transaction features.
    """
    amt = float(raw["amount"])
    
    return {
        # Monetary & Ratio Features
        "amount": amt,
        "log_amount": round(math.log1p(amt), 6),
        "transaction_amount_vs_sender_history": float(raw["transaction_amount_vs_sender_history"]),
        "request_amount_roundness": float(raw["request_amount_roundness"]),
        "request_acceptance_rate": float(raw["request_acceptance_rate"]),
        "request_frequency": int(raw["request_frequency"]),
        "time_to_respond_to_request": float(raw["time_to_respond_to_request"]),
        
        # Receiver & Counterparty Characteristics
        "receiver_account_age": float(raw["receiver_account_age"]),
        "receiver_transaction_history": float(raw["receiver_transaction_history"]),
        "requester_account_age": int(raw["requester_account_age"]),
        "handle_similarity_score": float(raw["handle_similarity_score"]),
        "handle_transaction_history": int(raw["handle_transaction_history"]),
        
        # Merchant Category Code Indicators
        "mcc_food": int(raw["mcc_food"]),
        "mcc_services": int(raw["mcc_services"]),
        "mcc_utilities": int(raw["mcc_utilities"]),
        "mcc_retail": int(raw["mcc_retail"]),
        "mcc_entertainment": int(raw["mcc_entertainment"]),
        "mcc_unknown": int(raw["mcc_unknown"]),
        
        # Authorization & Channel Indicators
        "session_source_link": int(raw["session_source_link"]),
        "pin_entry_pasted": int(raw["pin_entry_pasted"]),
        "auth_method_otp": int(raw["auth_method_otp"]),
        "is_collection_request": int(raw["is_collection_request"]),
        "handle_unverified": int(raw["handle_unverified"]),
        
        # Fraud & Risk Indicators
        "has_url_referrer": int(raw["has_url_referrer"]),
        "has_request_description": int(raw["has_request_description"]),
        "has_urgent_keywords": int(raw["has_urgent_keywords"]),
        "handle_typo_squatting": int(raw["handle_typo_squatting"]),
        "handle_registration_recent": int(raw["handle_registration_recent"]),
        "has_business_name_match": int(raw["has_business_name_match"])
    }
