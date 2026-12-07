# AURA — Aggression Uncovering Response Algorithm

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/docs/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AURA (Aggression Uncovering Response Algorithm)** is a research project for video aggression and anomaly classification using Hugging Face VideoMAE (`MCG-NJU/videomae-base`). It prepares 16-frame clips, fine-tunes classifiers, evaluates on held-out videos, and supports sliding-window inference through a CLI and local dashboard.

The source preview includes code, tests, and configuration. Bring your own datasets
and checkpoint to run inference. See the [model card](MODEL_CARD.md) for observed
performance and limitations and the [release checklist](docs/RELEASE.md) for release gates.

---

## 🚀 Key Features

- **VideoMAE Transfer Learning**: Wraps Vision Transformers for 16-frame spatial-temporal tubelet representations across 12 anomaly categories.
- **CPU & GPU Compatible**: Full support for Intel CPU training and inference without requiring discrete NVIDIA CUDA hardware.
- **Interactive Web Monitoring Dashboard**: Browser webcam predictions and annotated video uploads through a local server. Prediction frequency depends on the model and CPU.
- **Sliding-Window Inference**: 16-frame windows for video files and camera streams.
- **INT8 ONNX Quantization**: Export and compare FP32 and INT8 outputs against PyTorch on the same clips, with CPU latency measurements.
- **Paper-Quality Visualizations**: VideoMAE self-attention heatmap extraction overlaid on video clips, 300 DPI training loss/accuracy curves, and multi-class ROC & Precision-Recall curves.
- **Complete CLI Suite & tqdm Progress**: Interactive progress bars (`tqdm`) across preprocessing, evaluation, video inference, and visualization.

---

## 📌 12-Class Anomaly Taxonomy

AURA unifies heterogeneous surveillance benchmarks into a standardized 12-class schema:
`Normal`, `Violence`, `Abuse`, `Robbery`, `Accident`, `Explosion`, `Burglary`, `Fire`, `Theft`, `Shooting`, `Arrest`, `Vandalism`.

---

## 🗺️ Architectural Roadmap & Status

- [x] **Phase 1: Dataset Preprocessing** — Discovery, UCF frame grouping, 16-frame 224×224 uniform clip sampling, metadata generation (`scripts/prepare_dataset.py`).
- [x] **Phase 2: PyTorch Dataset Loader** — `AURAVideoDataset`, custom `collate_video_clips`, VideoMAE preprocessor integration (`aura/dataset.py`).
- [x] **Phase 3: VideoMAE Fine-Tuning** — Transfer learning classifier, backbone parameter freezing/unfreezing, TensorBoard logging, early stopping, checkpoint manager (`scripts/train.py`).
- [x] **Phase 4: Evaluation Pipeline** — Accuracy, Precision, Recall, F1 Score, Confusion Matrix plot, ROC-AUC, report generation (`scripts/evaluate.py`).
- [x] **Phase 5: Real-Time Inference** — 16-frame sliding window buffer, video annotation, folder prediction, live webcam stream (`scripts/infer.py`).
- [x] **Phase 6: Web Monitoring Dashboard** — Zero-dependency HTTP server, REST API, and sleek dark-mode Web UI (`scripts/run_dashboard.py`).
- [x] **Phase 7: Paper-Quality Visualizations** — VideoMAE attention heatmap clips, ROC/PR curves, and 300 DPI publication figure export (`scripts/visualize.py`).
- [x] **Phase 8: Model Optimization** — PyTorch to ONNX graph export, INT8 dynamic CPU quantization, and ONNX Runtime engine (`scripts/export_onnx.py`).

---

## ⚙️ Installation & Setup

Target runtime: **Python 3.12** inside virtual environment `aura_env` / `.venv`.

```powershell
# 1. Clone repository
git clone https://github.com/sameer-codes-ai/AURA-Aggression-Uncovering-Response-Algorithm-.git
cd AURA-Aggression-Uncovering-Response-Algorithm-

# 2. Create & activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install the CPU build of PyTorch and the remaining dependencies
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest -q
```

On Ubuntu or WSL, create the environment with `python3.12 -m venv aura_env`
and activate it with `source aura_env/bin/activate`, then run the same install
and test commands.

---

## 💻 Complete CLI Command Suite

### 1. Dataset Preparation (`scripts/prepare_dataset.py`)
```powershell
# Inspect raw source datasets
python scripts/prepare_dataset.py inspect

# Organize mixed UCF-Crime frames
python scripts/prepare_dataset.py organize

# Process raw videos into 16-frame 224x224 RGB clips
python scripts/prepare_dataset.py process --workers 4

# Assign whole videos to reproducible train/validation/test splits
python scripts/prepare_dataset.py split --seed 42

# Verify the processed data
python scripts/prepare_dataset.py verify-loader --split train --batch-size 4
```

The split manifest references the existing frames and groups video assignments by
source and label. Strata with fewer than three videos stay in training. Rebuild
the manifest explicitly with `split --overwrite` after changing the clip
inventory and start a new experiment if the assignments change. ShanghaiTech
requires a `video_id,label` CSV using the unified labels in `configs/dataset.yaml`.

### 2. Model Fine-Tuning (`scripts/train.py`)
```powershell
# Start a fresh run with held-out validation and keep its artifacts separate
python scripts/train.py --device cpu --epochs 10 --batch-size 1 --checkpoint-dir checkpoints/holdout --log-dir logs/holdout

# Continue to a higher total epoch count with the same split and training settings
python scripts/train.py --device cpu --epochs 15 --batch-size 1 --resume checkpoints/holdout/latest.pt --checkpoint-dir checkpoints/holdout --log-dir logs/holdout
```

If an interruption occurs during validation, resume with
`--resume checkpoints/holdout/pending-validation.pt` and the original training
settings. Training updates from that epoch are already saved. Validation starts
again from its first clip. After validation completes, use `latest.pt`.

### 3. Quantitative Evaluation (`scripts/evaluate.py`)
```powershell
# Calculate accuracy, F1 score, and export confusion matrix
python scripts/evaluate.py --checkpoint checkpoints/holdout/best.pt --split test --output-dir outputs/holdout
```

### 4. Real-Time Inference (`scripts/infer.py`)
```powershell
# Run inference on video file
python scripts/infer.py --checkpoint checkpoints/holdout/best.pt --source sample_video.mp4 --output outputs/annotated.mp4

# Run inference on live webcam stream (Press 'q' to exit)
python scripts/infer.py --checkpoint checkpoints/holdout/best.pt --source 0
```

### 5. Web Monitoring Dashboard (`scripts/run_dashboard.py`)
```powershell
# Launch real-time web monitoring server
python scripts/run_dashboard.py --checkpoint checkpoints/holdout/best.pt --port 8000
```
Open `http://127.0.0.1:8000` in your browser. The dashboard is a local research
demo. Its annotated uploads remain in `outputs/web_uploads/`.

### 6. Attention Maps & Publication Plots (`scripts/visualize.py`)
```powershell
# Plot measured training curves and held-out ROC/PR curves
python scripts/visualize.py --history logs/holdout/history.json --predictions outputs/holdout/predictions.json --output-dir outputs/holdout/figures

# Generate an attention overlay for a specific video or frame directory
python scripts/visualize.py --mode attention --checkpoint checkpoints/holdout/best.pt --source sample_video.mp4
```

### 7. Model Optimization & ONNX Export (`scripts/export_onnx.py`)
```powershell
# Export PyTorch checkpoint to ONNX format & apply INT8 quantization
python scripts/export_onnx.py --checkpoint checkpoints/holdout/best.pt --quantize --verify --verify-split test
```

### 8. Codebase Knowledge Graph (`graphify`)
```powershell
# Rebuild the interactive knowledge graph and report
python -m graphify update .

# Query the codebase knowledge graph
python -m graphify query "How does class-balanced loss work?"
```

---

## Evaluation Status

The historical checkpoint and its 68.65% accuracy were affected by the missing-split
fallback. Treat those results and any figures from the previous demo plotting
command as exploratory. Report generalization after training from scratch with
the split manifest and evaluating the selected checkpoint on the test split.
The evaluation report records the split and whether it matches the checkpoint's
training partition. Report macro F1 and per-class recall alongside accuracy.
The current run completed one epoch with 30.07% validation accuracy and 0.0962
macro F1 on 592 clips. The validation majority-class baseline is 54.05% accuracy
and held-out test results are pending.

---

## 📂 Repository Architecture

```text
aura/                   # Reusable core Python package
  ├── config.py         # YAML configuration loader & validation
  ├── dataset.py        # PyTorch AURAVideoDataset & DataLoader integration
  ├── dataset_sources.py # Source discovery & UCF frame grouping
  ├── evaluation.py     # Evaluation metrics, confusion matrix, report generator
  ├── inference.py      # Real-time 16-frame sliding-window inference engine
  ├── model.py          # AURAVideoMAEClassifier (HuggingFace VideoMAE wrapper)
  ├── optimization.py   # ONNX graph export, INT8 quantization & ONNX Runtime engine
  ├── preprocessing.py  # Uniform 16-frame sampler & PIL image preprocessor
  ├── training.py       # Trainer, EarlyStopping, CheckpointManager, tqdm progress bars
  ├── visualization.py  # AttentionVisualizer, ROC/PR curves & paper figures
  └── web/              # Real-Time Web Monitoring Dashboard & REST API
configs/                # YAML configuration files
scripts/                # Executable Command-Line Interfaces (CLIs)
tests/                  # Unit and regression tests
checkpoints/            # Saved model PyTorch (.pt) and ONNX (.onnx) checkpoints
outputs/                # Evaluation reports, plots, annotated videos, and web uploads
```

---

## 📜 License

The AURA source is available under the [MIT License](LICENSE). Datasets and
third-party model weights are obtained separately under their respective terms.
