"""
Class Imbalance Handler and Diagnostic Module for UPI Fraud Detection.
Analyzes target distribution and prepares weights without applying premature synthetic oversampling.
"""

from typing import List, Dict, Any
from collections import Counter


def analyze_imbalance(records: List[Dict[str, Any]], target_col: str = "is_fraud") -> Dict[str, Any]:
    """
    Computes class counts, fraud proportion, and imbalance ratio for the target variable.

    Args:
        records: List of transaction records.
        target_col: Name of the binary target column.

    Returns:
        Dictionary containing class statistics and imbalance metrics.
    """
    targets = [int(r.get(target_col, 0)) for r in records]
    counts = Counter(targets)
    total = len(targets)

    legitimate = counts.get(0, 0)
    fraud = counts.get(1, 0)

    imbalance_ratio = round(legitimate / fraud, 2) if fraud > 0 else float("inf")
    fraud_pct = round((fraud / total) * 100, 2) if total > 0 else 0.0
    legit_pct = round((legitimate / total) * 100, 2) if total > 0 else 0.0

    return {
        "total_samples": total,
        "legitimate_count": legitimate,
        "legitimate_percentage": legit_pct,
        "fraud_count": fraud,
        "fraud_percentage": fraud_pct,
        "imbalance_ratio": f"{imbalance_ratio}:1",
        "recommended_handling": "Cost-sensitive weighted loss / Focal loss or SMOTE during model training"
    }
