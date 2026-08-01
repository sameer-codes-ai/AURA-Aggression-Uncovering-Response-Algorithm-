# AURA — Aggression Uncovering Response Algorithm

AURA is a CPU-compatible video aggression and anomaly classification project built around transfer learning with Hugging Face VideoMAE (`MCG-NJU/videomae-base`). The repository is organised as an incremental, production-quality research workflow: dataset preparation, PyTorch data loading, fine-tuning, quantitative evaluation, and real-time sliding-window inference on videos or webcam streams.

## Roadmap & Status

- [x] **Phase 1: Dataset Preprocessing** — Multi-dataset discovery, UCF frame grouping, 16-frame 224×224 uniform clip sampling, metadata generation.
- [x] **Phase 2: PyTorch Dataset Loader** — `AURAVideoDataset`, custom `collate_video_clips`, VideoMAE preprocessor integration.
- [x] **Phase 3: VideoMAE Fine-Tuning** — Transfer learning classifier, backbone parameter freezing/unfreezing, TensorBoard logging, early stopping, checkpoint manager.
- [x] **Phase 4: Evaluation Pipeline** — Accuracy, Precision, Recall, F1 Score, Confusion Matrix plot, ROC-AUC, report generation.
- [x] **Phase 5: Real-Time Inference** — 16-frame sliding window buffer, video annotation, folder prediction, live webcam stream.
- [ ] **Phase 6: Web Dashboard** — Flask / FastAPI REST API and live monitoring dashboard.
- [ ] **Phase 7: Paper-Quality Visualizations** — Attention map visualizers and publication figures.
- [ ] **Phase 8: Model Optimization** — Quantization & ONNX runtime export for low-power edge devices.

---

## Installation & Setup

Python 3.12 is the target runtime (`aura_env`).

```powershell
# Create & activate environment
python -m venv aura_env
.\aura_env\Scripts\Activate.ps1   # Windows PowerShell (or 'source aura_env/bin/activate' on WSL2)

# Install project dependencies
python -m pip install -r requirements.txt
```

---

## Quickstart Guide

### 1. Dataset Preparation (`scripts/prepare_dataset.py`)

Inspect raw source datasets:
```powershell
python scripts/prepare_dataset.py inspect
```

Group mixed UCF-Crime frames into per-video directories:
```powershell
python scripts/prepare_dataset.py organize
```

Process raw datasets into 16-frame 224×224 RGB clips under `processed/`:
```powershell
python scripts/prepare_dataset.py process --workers 4
```

Verify PyTorch Dataset loader:
```powershell
python scripts/prepare_dataset.py verify-loader --split train --batch-size 4
```

### 2. Model Fine-Tuning (`scripts/train.py`)

Train VideoMAE with a frozen backbone (transfer learning):
```powershell
python scripts/train.py --epochs 10 --batch-size 4 --lr 5e-5 --device auto
```

Progressive unfreezing after epoch 3:
```powershell
python scripts/train.py --epochs 10 --batch-size 4 --unfreeze-epoch 3
```

Resume training from a saved checkpoint:
```powershell
python scripts/train.py --resume checkpoints/latest.pt
```

Monitor training progress with TensorBoard:
```powershell
tensorboard --logdir logs
```

### 3. Quantitative Evaluation (`scripts/evaluate.py`)

Evaluate best checkpoint model on the test split:
```powershell
python scripts/evaluate.py --checkpoint checkpoints/best.pt --split test --output-dir outputs/eval_test
```
Generates `metrics.json`, `classification_report.txt`, and `confusion_matrix.png` in `outputs/eval_test`.

### 4. Real-Time Inference (`scripts/infer.py`)

**Inference on Video File:**
```powershell
python scripts/infer.py --checkpoint checkpoints/best.pt --source path/to/sample_video.mp4 --output outputs/annotated_video.mp4
```

**Inference on Image Folder:**
```powershell
python scripts/infer.py --checkpoint checkpoints/best.pt --source path/to/frame_folder
```

**Real-Time Live Webcam Stream:**
```powershell
python scripts/infer.py --checkpoint checkpoints/best.pt --source 0
```
(Press `q` in the OpenCV window to exit the live webcam preview.)

---

## Repository Layout

```text
aura/              Reusable application package
  ├── config.py         Dataset & configuration loader
  ├── dataset.py        PyTorch AURAVideoDataset & DataLoader integration
  ├── dataset_sources.py Discovery & UCF frame grouping
  ├── evaluation.py     Evaluation metrics, confusion matrix, report generator
  ├── inference.py      Sliding-window video/webcam inference engine
  ├── model.py          AURAVideoMAEClassifier transfer learning model
  ├── preprocessing.py  Uniform clip sampler & PIL preprocessor
  └── training.py       Trainer, EarlyStopping, CheckpointManager, MetricsTracker
configs/           YAML configuration files
  ├── dataset.yaml      Dataset paths, unified label mappings
  └── train.yaml        Default fine-tuning hyperparameters
scripts/           Command-line entry points
  ├── prepare_dataset.py Dataset CLI (inspect, organize, process, verify-loader)
  ├── train.py           Training & fine-tuning CLI
  ├── evaluate.py        Model evaluation CLI
  └── infer.py          Real-time video, folder & webcam inference CLI
datasets/          Raw source dataset storage (Git ignored)
processed/         Generated 16-frame 224x224 RGB clips (Git ignored)
checkpoints/        Saved model PyTorch checkpoints (.pt) (Git ignored)
outputs/            Evaluation reports, plots, annotated videos (Git ignored)
logs/               TensorBoard logs (Git ignored)
tests/             Automated test suites
notebooks/          Exploratory research notebooks
```

---

## License

This repository is an educational research project. Add a license before public distribution.