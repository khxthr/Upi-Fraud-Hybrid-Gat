# Data Directory

This directory is reserved for local datasets and generated graph artifacts used by the pipeline.

- `raw/`: Place raw input transaction CSV files (`transactions.csv`) here (ignored by Git).
- `processed/`: Cleaned transactions, engineered feature tables, and labels (ignored by Git).
- `graph/`: Generated heterogeneous graph files (`nodes.csv`, `edges.csv`, `graph_data.pt`, ignored by Git).

No datasets, real banking records, or credentials are stored in this repository.
