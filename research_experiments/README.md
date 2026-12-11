# Research experiments (paper supplement)

Scripts and small result files for the paper "Leakage-Controlled Evaluation of a Hybrid Graph Attention Framework for UPI Payment Fraud Detection on Synthetic Data".

All data used here are synthetic. They are not real UPI or NPCI transactions, and nothing here is a production validation. The primary dataset is a Kaggle-hosted synthetic table; its own licence has not been verified, and it is not redistributed under this repository's MIT licence.

## Optional Dependencies & Execution Notes

- In addition to the core project dependencies in `../requirements.txt`, several analysis and tabular baseline scripts in this folder require optional packages not included in the root `requirements.txt`:
  - `scipy` (used by `e1_summarise.py`, `e9_causal_graph_replay.py`, `e14_e12_predictions.py`)
  - `lightgbm` (used by `e8_tabular.py`, `e11_domain_adapt.py`)
- These scripts are **not immediately executable** out of the box: paths inside the scripts point to the authors' working directories and external artefacts (datasets, model checkpoints, and per-transaction prediction archives) that are not included in this repository. Local paths and environment variables (such as `A8_DIR`, `A8_RAW`, `A8_GRAPH`) must be configured before re-running. Experiments E6, E7, E3, E4, E5, E8, E9 are still being run; their results will be added when finished.
