# AURA Developer & Architecture Guide

Welcome to the **AURA (Aggression Uncovering Response Algorithm)** developer guide. This document explains the codebase architecture, module responsibilities, custom dataset integration, and extension workflows.

---

## 1. Directory Structure & Architecture Overview

```
AURA-Aggression-Uncovering-Response-Algorithm/
├── aura/                       # Reusable core Python package
│   ├── __init__.py             # Exports top-level API components
│   ├── config.py               # YAML configuration loader & validation
│   ├── dataset.py              # PyTorch AURAVideoDataset & DataLoader
│   ├── dataset_sources.py      # UCF-Crime, Real Life Violence, ShanghaiTech discovery
│   ├── evaluation.py           # Evaluator, confusion matrix & metrics computation
│   ├── inference.py            # Real-time sliding window & video annotation engine
│   ├── model.py                # AURAVideoMAEClassifier (HuggingFace VideoMAE wrapper)
│   ├── optimization.py         # ONNX graph export, INT8 quantization & session
│   ├── preprocessing.py        # 16-frame uniform sampler & PIL image processor
│   ├── training.py             # Trainer, EarlyStopping, CheckpointManager & tqdm bars
│   ├── visualization.py        # AttentionVisualizer, ROC/PR curves & paper figures
│   └── web/                    # Real-Time Web Monitoring Dashboard
│       ├── app.py              # Zero-dependency HTTP server & REST APIs
│       └── static/             # Single-page web UI (index.html, styles.css, main.js)
├── configs/                    # YAML configuration files
│   ├── dataset.yaml            # Paths, split ratios, and 12-class mappings
│   └── train.yaml              # Training hyperparameters, learning rates, epochs
├── scripts/                    # Command-Line Interfaces (CLIs)
│   ├── prepare_dataset.py      # Dataset inspect, organize, process & loader verification
│   ├── train.py                # Model fine-tuning & checkpoint resumption CLI
│   ├── evaluate.py             # Test split evaluation & metrics exporter
│   ├── infer.py                # Video file, directory, and live webcam prediction CLI
│   ├── run_dashboard.py        # Web dashboard & monitoring server launcher
│   ├── visualize.py            # Attention heatmap & publication figure generator
│   └── export_onnx.py          # PyTorch to ONNX converter & INT8 quantizer
├── docs/index.html             # Offline results explorer
├── tests/                      # Pytest unit and regression tests
├── checkpoints/                # Saved PyTorch (.pt) and ONNX (.onnx) model checkpoints
├── outputs/                    # Processed evaluation reports, plots & web uploads
├── README.md                   # Repository overview & quick start
└── MODEL_CARD.md               # Hugging Face-style model documentation
```

---

## 2. Extending AURA with Custom Datasets

To add a new video dataset source:

1. Add your dataset folder structure under `datasets/your_dataset_name`.
2. Add a new source mapping entry in `configs/dataset.yaml`:
   ```yaml
   sources:
     my_custom_dataset:
       type: folder_per_video # Supported: "folder_per_video", "ucf_mixed_frames", "shanghaitech_frames", "video_files"
       path: datasets/my_custom_dataset
       split: train
       categories:
         Violence: Violence
         Normal: Normal
   ```
3. Run dataset inspection and clip preprocessing:
   ```powershell
   python scripts/prepare_dataset.py inspect
   python scripts/prepare_dataset.py process --workers 4
   ```

---

## 3. Customizing Model Backbone & Head

The `AURAVideoMAEClassifier` in `aura/model.py` wraps Hugging Face's `VideoMAEForVideoClassification`:
- To unfreeze more encoder layers during fine-tuning:
  ```python
  model.unfreeze_last_n_layers(n=4)
  ```
- To inspect total trainable parameters:
  ```python
  trainable, total = model.get_trainable_parameters_count()
  print(f"Trainable Parameters: {trainable:,} / {total:,}")
  ```

---

## 4. Running the Complete CLI Suite

```powershell
# 1. Preprocess Clips
python scripts/prepare_dataset.py process --workers 4
python scripts/prepare_dataset.py split --clean --seed 42 --manifest outputs/clean-seed42/splits.json

# 2. Fine-Tune Model
python scripts/train.py --manifest outputs/clean-seed42/splits.json --device cpu --threads 4 --seed 42 --batch-size 1 --loss-type ce --class-weights none --balanced-sampling --monitor-metric val_f1 --no-early-stopping --checkpoint-dir checkpoints/clean-seed42 --log-dir logs/clean-seed42 --epochs 10

# 3. Evaluate Metrics & Confusion Matrix
python scripts/evaluate.py --checkpoint checkpoints/clean-seed42/best.pt --split test --output-dir outputs/clean-seed42 --manifest outputs/clean-seed42/splits.json

# 4. Run Video Inference
python scripts/infer.py --checkpoint checkpoints/clean-seed42/best.pt --source sample.mp4 --output outputs/annotated.mp4

# 5. Launch Web Dashboard
python scripts/run_dashboard.py --checkpoint checkpoints/clean-seed42/best.pt --port 8000

# 6. Export and check FP32 ONNX on validation clips
python scripts/export_onnx.py --checkpoint checkpoints/clean-seed42/best.pt --verify --verify-split val --manifest outputs/clean-seed42/splits.json
```
