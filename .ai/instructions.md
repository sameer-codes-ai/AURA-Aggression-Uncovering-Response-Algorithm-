# AURA AI Developer Guidelines & Context

## Project Overview
AURA (Aggression Uncovering Response Algorithm) is a VideoMAE-based video anomaly and aggression detection system designed for surveillance monitoring.
- **Core Package**: `aura/`
- **CLIs**: `scripts/`
- **Config**: `configs/`
- **Datasets / Processed**: `datasets/`, `processed/`
- **Checkpoints**: `checkpoints/`
- **Outputs**: `outputs/`

## Graphify Knowledge Graph
Graphify is installed in the project virtual environment (`.venv`).
- Generate / update knowledge graph:
  ```powershell
  .\.venv\Scripts\python.exe -m graphify.cli .
  ```
- Output artifacts reside in `graphify-out/`:
  - `graph.json` - Knowledge graph nodes and edges
  - `graph.html` - Interactive visualization
  - `GRAPH_REPORT.md` - Community detection and architecture report
- Query the graph:
  ```powershell
  .\.venv\Scripts\python.exe -m graphify.cli query "<question>"
  ```

## Class Imbalance Mitigation
AURA handles extreme class imbalance across 12 anomaly categories:
1. **Weighted Cross-Entropy Loss / Focal Loss**:
   Inverse-frequency class weights ($w_c = \frac{N}{C \cdot N_c}$) are computed from training class counts to penalize errors on rare crime categories (`Shooting`, `Explosion`, `Abuse`, etc.).
2. **Weighted Random Sampling**:
   `AURAVideoDataset` and `create_dataloader` support `WeightedRandomSampler` to ensure uniform batch representation across rare and majority classes.
3. **Backbone Unfreezing**:
   Transfer learning fine-tuning supports unfreezing top encoder layers via `--unfreeze-epoch`.
