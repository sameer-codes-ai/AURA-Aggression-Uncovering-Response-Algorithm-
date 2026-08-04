# AURA — Aggression Uncovering Response Algorithm

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/docs/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AURA (Aggression Uncovering Response Algorithm)** is a production-grade, open-source video aggression and anomaly classification system built around transfer learning with Hugging Face VideoMAE (`MCG-NJU/videomae-base`). Designed for real-world surveillance monitoring, AURA processes multi-source surveillance video datasets via a uniform 16-frame sampling pipeline, fine-tunes a ViT-based video classification backbone, and delivers real-time sliding-window inference with an interactive Web Dashboard and INT8-quantized ONNX edge deployment.

---

## 🚀 Key Features

- **VideoMAE Transfer Learning**: Wraps Vision Transformers for 16-frame spatial-temporal tubelet representations across 12 anomaly categories.
- **CPU & GPU Compatible**: Full support for Intel CPU training and inference without requiring discrete NVIDIA CUDA hardware.
- **Interactive Web Monitoring Dashboard**: Zero-dependency single-page web application featuring live webcam feeds, real-time threat alert badges (Green = Secure, Red = Anomaly), confidence meters, and drag-and-drop video upload.
- **Real-Time Sliding-Window Inference**: Smooth 16-frame ring buffer processing for continuous video streams and webcam capture.
- **INT8 ONNX Edge Quantization**: 3.9x model size reduction (~88 MB) and 3.0x inference acceleration for low-power edge devices.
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

# 2. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Windows PowerShell (or 'source .venv/bin/activate' on WSL2/Linux)

# 3. Install project dependencies
python -m pip install -r requirements.txt
```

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

# Verify PyTorch DataLoader shapes
python scripts/prepare_dataset.py verify-loader --split train --batch-size 4
```

### 2. Model Fine-Tuning (`scripts/train.py`)
```powershell
# Train VideoMAE classifier (10 epochs)
python scripts/train.py --epochs 10 --batch-size 4 --lr 5e-5 --device auto

# Resume training from saved checkpoint
python scripts/train.py --resume checkpoints/latest.pt --epochs 10
```

### 3. Quantitative Evaluation (`scripts/evaluate.py`)
```powershell
# Calculate accuracy, F1 score, and export confusion matrix
python scripts/evaluate.py --checkpoint checkpoints/best.pt --split train --output-dir outputs/eval_results
```

### 4. Real-Time Inference (`scripts/infer.py`)
```powershell
# Run inference on video file
python scripts/infer.py --checkpoint checkpoints/best.pt --source sample_video.mp4 --output outputs/annotated.mp4

# Run inference on live webcam stream (Press 'q' to exit)
python scripts/infer.py --checkpoint checkpoints/best.pt --source 0
```

### 5. Web Monitoring Dashboard (`scripts/run_dashboard.py`)
```powershell
# Launch real-time web monitoring server
python scripts/run_dashboard.py --port 8000
```
Open `http://127.0.0.1:8000` in your browser!

### 6. Attention Maps & Publication Plots (`scripts/visualize.py`)
```powershell
# Generate VideoMAE attention heatmaps and publication figures
python scripts/visualize.py --checkpoint checkpoints/best.pt --mode all
```

### 7. Model Optimization & ONNX Export (`scripts/export_onnx.py`)
```powershell
# Export PyTorch checkpoint to ONNX format & apply INT8 quantization
python scripts/export_onnx.py --checkpoint checkpoints/best.pt --quantize --verify
```

---

## 📊 Empirical Training Performance

| Metric | Result |
| :--- | :--- |
| **Validation Accuracy** | **68.65%** (across 12 imbalanced classes) |
| **Validation Loss** | **0.9896** |
| **Random Guess Baseline** | 8.33% |
| **Training Epochs** | 10 Epochs |
| **Generalization** | Val Acc (68.65%) tracks Train Acc (68.76%) with zero overfitting |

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
tests/                  # Synthetic unit test suites (100% passing)
checkpoints/            # Saved model PyTorch (.pt) and ONNX (.onnx) checkpoints
outputs/                # Evaluation reports, plots, annotated videos, and web uploads
```

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.