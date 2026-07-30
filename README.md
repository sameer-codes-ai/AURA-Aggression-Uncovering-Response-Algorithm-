# AURA — Aggression Uncovering Response Algorithm

AURA is a CPU-compatible video aggression and anomaly classification project built around transfer learning with Hugging Face VideoMAE. The repository is organised as an incremental research-to-production workflow: dataset preparation, data loading, fine-tuning, evaluation, and real-time inference.

## Current phase

Phase 1 is implemented: a repeatable dataset inspection, UCF frame grouping, and clip-preprocessing pipeline. Later phases intentionally remain out of scope until their dependencies are ready.

## Setup

Python 3.12 is the target runtime. Create and activate the `aura_env` environment, then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Dataset locations and unified labels live in `configs/dataset.yaml`. Dataset files are intentionally ignored by Git.

## Dataset preparation

Inspect every configured source:

```powershell
python scripts/prepare_dataset.py inspect
```

Group the mixed UCF-Crime frames into per-video directories. This does not alter the original dataset; it writes a separate organised copy.

```powershell
python scripts/prepare_dataset.py organize
```

Create 16-frame, 224×224 RGB clips. Each source video becomes one uniformly sampled clip under `processed/<split>/<label>/`.

```powershell
python scripts/prepare_dataset.py process
```

Use `--help` on any command for options such as `--source`, `--workers`, `--overwrite`, or `--dry-run`.

## Layout

```text
aura/              Reusable application package
configs/           Dataset and runtime configuration
scripts/           Command-line entry points
datasets/          Raw data (ignored)
processed/         Generated clips (ignored)
tests/             Automated tests
models/             Model wrappers (Phase 3)
checkpoints/        Training checkpoints (ignored)
outputs/            Evaluation and inference outputs (ignored)
logs/               Runtime logs (ignored)
notebooks/          Exploratory work
```

## License

This repository is an educational research project. Add a license before public distribution.