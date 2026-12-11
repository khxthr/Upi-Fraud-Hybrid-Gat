# UPI Fraud Hybrid GAT

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Data notice.** All datasets used in this project are synthetic. They are not real UPI or NPCI transactions. This repository is a research prototype and has not been validated for production use. The primary dataset is a Kaggle-hosted synthetic table whose own licence has not been verified; it is not redistributed under this repository's MIT licence.
>
> Scripts and small result files for the accompanying paper are in `research_experiments/`.

A Graph AI-based fraud detection framework for Unified Payments Interface (UPI) transactions. It combines a Heterogeneous Graph Attention Network (Hybrid GAT) over entity relationships (`USER`, `MERCHANT`, `DEVICE`, `LOCATION`) with leakage-safe behavioral and dynamic graph features, probability calibration, a multi-dimensional Risk Engine, explainability reporting, and an interactive web/CLI interface.

## Main Features

- **Leakage-Safe Feature & Preprocessing Pipeline**: Cleans transaction records, encodes categorical telemetry, normalizes continuous features using training-split statistics only, and computes sequential user behavioral and temporal features.
- **Heterogeneous Entity Graph Construction**: Builds multi-relational graphs connecting `USER`, `MERCHANT`, `DEVICE`, and `LOCATION` nodes (`TRANSACTED_WITH`, `USED_DEVICE`, `LOCATED_AT`, and reverse relations) alongside query-before-update dynamic graph features and session entity lifecycle tracking (`COLD_START`, `WARMING`, `ESTABLISHED`).
- **Hybrid GAT Architecture**: Combines 2-layer PyTorch Geometric `HeteroConv` / `GATv2Conv` message passing with tabular transaction features and dynamic graph statistics into a unified transaction classifier.
- **Multi-Dimensional Risk Engine & Policy Decisions**: Blends calibrated GAT fraud probability with rule-based evaluators across transaction, behavioral, graph topology, and device/location dimensions to produce `ALLOW`, `MFA_REQUIRED`, or `BLOCK_OR_FLAG` decisions.
- **Explainability Layer**: Generates human-readable summaries, top contributing risk factors, triggered policy rules, and graph context evidence.
- **Web Dashboard & CLI Runner**: Zero-framework Python `http.server` REST API + HTML/CSS/JS dashboard (`frontend/app.py`) and interactive CLI (`scripts/run_demo.py`, `src/demo/run_detection.py`).

## Technology Stack

- **Language**: Python 3.10+
- **Deep Learning & Graph ML**: PyTorch (`torch`), PyTorch Geometric (`torch-geometric`)
- **Data & ML Utilities**: NumPy, Pandas, scikit-learn, NetworkX, PyYAML
- **Visualization (Training Curves)**: Matplotlib, Seaborn
- **Web Interface**: Python standard library `http.server` + Vanilla HTML5 / CSS3 / JavaScript
- **Testing**: `pytest`

## Project Structure

```text
.
├── .env.example                    # Non-secret environment variable template
├── .gitignore
├── config.yaml                     # Model, training, split, and risk engine configuration
├── requirements.txt                # Python dependencies
├── README.md
├── data/
│   ├── README.md
│   ├── raw/.gitkeep                # Place input transactions.csv here
│   ├── processed/.gitkeep          # Cleaned records, features, labels, feature dictionary
│   └── graph/.gitkeep              # Built nodes.csv, edges.csv, graph_data.pt
├── models/
│   ├── gat/.gitkeep                # Trained GAT checkpoint (gat_model.pt)
│   └── deployed/.gitkeep           # Optional deployment bundle (hybrid_gat_frozen_43_bundle.pt)
├── logs/.gitkeep
├── frontend/
│   ├── __init__.py
│   ├── app.py                      # HTTP server & REST API (/api/detect, /api/scenarios, /api/health, /api/history)
│   ├── components/                 # Form parser, risk/explanation/graph/monitoring formatters
│   └── static/                     # Web UI (index.html, app.js, style.css)
├── scripts/
│   └── run_demo.py                 # Unified launcher for web UI, CLI REPL, and preset scenarios
├── research_experiments/           # Supplementary paper experiment scripts, specs, and CSV summaries
├── src/
│   ├── __init__.py
│   ├── config/                     # Path and project settings
│   ├── preprocessing/              # Loading, cleaning, encoding, timestamp & normalization utilities
│   ├── features/                   # Transaction, temporal, behavioral extractors & pipeline
│   ├── graph/                      # Heterogeneous node/edge builders, dynamic graph features & registry
│   ├── models/                     # HybridGATModel, training loop, evaluation utilities, FraudPredictor
│   ├── risk_engine/                # Probability scaling, heuristic rules, weighted scoring, DecisionEngine
│   ├── explainability/             # Feature & graph explainers and ExplanationGenerator
│   └── demo/                       # Interactive inference engine (demo_engine.py) & CLI runner (run_detection.py)
└── tests/                          # Unit and checkpoint-conditional integration tests
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/khxthr/Upi-Fraud-Hybrid-Gat.git
   cd Upi-Fraud-Hybrid-Gat
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
   > **Note**: Depending on your platform and PyTorch version, `torch-geometric` may require platform-specific wheels from the official [PyTorch Geometric installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

4. **Optional environment overrides**:
   ```bash
   cp .env.example .env
   ```

## Important Prerequisites (Datasets & Trained Checkpoints Not Included)

**Datasets and pre-trained model checkpoints (`.csv`, `.pt`) are intentionally excluded from this repository.** As a result, the full interactive web UI, CLI demo, and training pipeline **do not run immediately after installation** until you provide local data and train or supply a model checkpoint:

- **What runs out-of-the-box after installation**:
  - Standalone `RiskEngine` heuristic scoring (`src/risk_engine/`), `ExplanationGenerator`, feature/graph builder modules on in-memory inputs, and the independent unit tests (`pytest tests/` — checkpoint-dependent integration tests automatically skip when no checkpoint is present).
- **What requires local data and/or a trained model checkpoint**:
  - **Training (`python3 -m src.models.train`)**: Requires a raw transaction CSV at `data/raw/transactions.csv` conforming to the schema expected by `src/preprocessing/data_cleaner.py`. Note that this repository does not include a built-in synthetic data generator.
  - **Web Dashboard (`frontend/app.py`, `scripts/run_demo.py`)**: Requires a trained checkpoint at `models/gat/gat_model.pt` (produced by training) or `models/deployed/hybrid_gat_frozen_43_bundle.pt`.
  - **Terminal Dataset Runner (`src/demo/run_detection.py`)**: Requires `data/processed/*`, `data/graph/graph_data.pt`, and `models/gat/gat_model.pt`.

## Configuration

Model hyperparameters, chronological split ratios, input/output paths, and Risk Engine weights/thresholds are defined in `config.yaml`:

- `data`: Paths for raw CSV, processed CSVs, and serialized `graph_data.pt`.
- `split`: Chronological `train_ratio` (0.70), `val_ratio` (0.15), `test_ratio` (0.15).
- `model`: `HybridGAT` hidden dimensions, attention heads, layers, and dropout.
- `training`: Learning rate, early stopping patience, seed, and loss weighting.
- `risk_engine`: Component weights (`model_risk`, `transaction_risk`, `behavioral_risk`, `graph_risk`, `device_location_risk`) and policy tier bounds (`ALLOW`: 0–39, `MFA_REQUIRED`: 40–69, `BLOCK_OR_FLAG`: 70–100).

## Preparing Data & Training Locally

Once you place an input dataset at `data/raw/transactions.csv`, run the preprocessing, feature engineering, graph construction, and training stages:

```bash
python3 -c "from src.preprocessing.data_loader import load_raw_transactions, save_processed_transactions, save_labels; from src.preprocessing.data_cleaner import clean_transactions; raw = load_raw_transactions(); clean, _ = clean_transactions(raw); save_processed_transactions(clean); save_labels(clean)"
python3 -c "from src.features.feature_pipeline import run_feature_pipeline; run_feature_pipeline()"
python3 -c "from src.graph.graph_builder import construct_upi_graph; construct_upi_graph()"
python3 -m src.models.train
```

This produces `data/graph/graph_data.pt` and saves the trained checkpoint to `models/gat/gat_model.pt`.

## Running the Demo (After Providing/Training a Checkpoint)

### Launch Web Dashboard
```bash
python3 scripts/run_demo.py --web --port 8080
# or directly:
python3 frontend/app.py --host 127.0.0.1 --port 8080
```
Open `http://127.0.0.1:8080/` in a browser.

### Launch Interactive CLI / Run Preset Scenario
```bash
python3 scripts/run_demo.py --cli
python3 scripts/run_demo.py --scenario 1
```

### API Example (`POST /api/detect`)
```bash
curl -X POST http://127.0.0.1:8080/api/detect \
  -H "Content-Type: application/json" \
  -d '{
    "amount": 1250.0,
    "user_id": "user_001",
    "merchant_id": "merchant_001",
    "transaction_type": "P2M",
    "user_txn_velocity_1h": 1
  }'
```

## Running Tests

Run the full test suite (independent unit tests execute immediately; checkpoint/dataset-dependent tests skip cleanly if local artifacts are absent):

```bash
pytest tests/ -v
```

## Supplementary Research Experiments (`research_experiments/`)

The `research_experiments/` directory contains supplementary experiment scripts, run-spec JSON files (`specs/`), and summary CSV tables (`results/`). These scripts are kept separate from the core `src/` application and require external datasets, saved checkpoints, local path adjustments, and optional dependencies (`scipy`, `lightgbm` documented in [`research_experiments/README.md`](research_experiments/README.md)); they are not immediately executable out of the box.

## Contributors

- **Khathir R V**
- **S Praveen Kumar**

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
