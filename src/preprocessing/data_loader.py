"""
Data Loader Module for UPI Fraud Detection
Handles safe loading of raw data and persistence of processed artifacts.
"""

import os
import csv
from typing import List, Dict, Any, Tuple


def load_raw_transactions(file_path: str = "data/raw/transactions.csv") -> List[Dict[str, Any]]:
    """
    Safely loads the raw transactions CSV without modifying the source file.

    Args:
        file_path: Relative or absolute path to the raw transactions CSV.

    Returns:
        List of transaction records as dictionaries.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Raw transaction dataset not found at: {file_path}")

    with open(file_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        records = list(reader)

    return records


def save_processed_transactions(
    records: List[Dict[str, Any]],
    file_path: str = "data/processed/transactions_clean.csv"
) -> None:
    """
    Saves the cleaned and preprocessed transactions to a CSV file.

    Args:
        records: List of cleaned transaction dictionaries.
        file_path: Destination path for the clean CSV.
    """
    if not records:
        raise ValueError("Cannot save empty records to processed transactions.")

    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    fieldnames = list(records[0].keys())

    with open(file_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def save_labels(
    records: List[Dict[str, Any]],
    file_path: str = "data/processed/labels.csv"
) -> None:
    """
    Extracts transaction_id and is_fraud target label and saves to labels.csv.

    Args:
        records: List of transaction records containing transaction_id and is_fraud.
        file_path: Destination path for the labels CSV.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    with open(file_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["transaction_id", "is_fraud"])
        writer.writeheader()
        for r in records:
            writer.writerow({
                "transaction_id": r["transaction_id"],
                "is_fraud": r["is_fraud"]
            })
