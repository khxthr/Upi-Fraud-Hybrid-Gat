"""Central configuration for paths, random seed, model parameters, and application settings."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_NAME = "Graph AI-Based Real-Time Fraud Detection Framework for UPI Payments"
RANDOM_SEED = 42
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
GRAPH_DATA_DIR = DATA_DIR / "graph"
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOG_DIR = PROJECT_ROOT / "logs"