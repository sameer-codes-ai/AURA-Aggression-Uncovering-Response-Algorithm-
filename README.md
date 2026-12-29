# AURA — Aggression Uncovering Response Algorithm

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co/docs/transformers/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AURA (Aggression Uncovering Response Algorithm)** is a research project for video aggression and anomaly classification using Hugging Face VideoMAE (`MCG-NJU/videomae-base`). It prepares 16-frame clips, fine-tunes classifiers, evaluates on held-out videos, and supports sliding-window inference through a CLI and local dashboard.

**Research preview.** The CPU run selected epoch 204 out of 500 by validation
macro-F1. On 538 test clips from the v2 split, that checkpoint reached
**0.180 macro-F1 and 51.9% accuracy**. Follow-up review found suspected footage
overlaps across splits. Use AURA for experiments and controlled demonstrations.
See the [model card](MODEL_CARD.md#v2-split-epoch-204) and
[release checklist](docs/RELEASE.md).

**Try the demo.** Download or clone the source and open [docs/index.html](docs/index.html)
in a browser to explore the historical epoch-19 confusion matrix. It works offline
without any installation. For new predictions, run the local dashboard below
with your own trained checkpoint. The source package excludes datasets and weights.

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

Clone the repository and open a terminal in the folder containing
`requirements.txt`. Use **Python 3.12** in a virtual environment.

```powershell
# Create and activate a Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install the CPU build of PyTorch and the remaining dependencies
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
python scripts/prepare_dataset.py split --clean --seed 42 --manifest outputs/clean-seed42/splits.json

# Verify the processed data
python scripts/prepare_dataset.py verify-loader --manifest outputs/clean-seed42/splits.json --split train --batch-size 1
```

If processed clips already exist, start at the split command. If the verified
manifest already exists, use `verify-loader`; do not overwrite the prior run.
The v2 manifest references existing frames, records per-clip digests and lists
excluded paths with reasons. Identical sequences are deduplicated before
stratification. Conflicting labels and ShanghaiTech clips without matching
CSV annotations are excluded without deleting files. Groups with fewer than
three videos stay in training. Use a new manifest and run name after data changes.
Raw ShanghaiTech preprocessing requires a `video_id,label` CSV. To process just
the other two sources, pass `--source real_life_violence --source ucf_crime`
to `process`. Extract raw archives into the paths in `configs/dataset.yaml` first.

### 2. Model Fine-Tuning (`scripts/train.py`)
```powershell
# Start a fresh CPU run with cached features and held-out validation
python scripts/train.py --manifest outputs/clean-seed42/splits.json --device cpu --threads 12 --freeze-backbone --cache-features --seed 42 --batch-size 1 --loss-type ce --class-weights none --balanced-sampling --monitor-metric val_f1 --no-early-stopping --checkpoint-dir checkpoints/clean-seed42 --log-dir logs/clean-seed42 --epochs 10

# Continue to a higher total epoch count with the same split and training settings
python scripts/train.py --manifest outputs/clean-seed42/splits.json --device cpu --threads 12 --freeze-backbone --cache-features --seed 42 --batch-size 1 --loss-type ce --class-weights none --balanced-sampling --monitor-metric val_f1 --no-early-stopping --checkpoint-dir checkpoints/clean-seed42 --log-dir logs/clean-seed42 --epochs 15 --resume checkpoints/clean-seed42/latest.pt
```

With `--cache-features`, the first run encodes each training and validation
clip once, one clip at a time. If extraction stops, repeat the same command
to reuse completed clips. The cache lives in `outputs/videomae-features/`
by default. Use `--cache-features <directory>` to choose another location.
The CLI still verifies the v2 manifest at startup. Changes to the split or
encoder weights select a separate cache.

Training and validation then read pooled features from RAM. The classifier,
optional normalization layer, dropout and balanced sampling still run each
epoch. `--batch-size` controls the head update batch size. Larger batches
reduce optimizer steps and can change training results. Adjust `--threads`
for your CPU. Omit `--cache-features` for an unfrozen backbone or scheduled
unfreezing. Checkpoints remain compatible with evaluation and inference.

Use a fresh checkpoint directory and log directory. Never resume an old
checkpoint on a different split. Resume with the original training flags:
changes to the loss, sampling, batch size or optimizer settings are rejected
for new checkpoints. The CLI keeps the backbone frozen by default. Only use
`--unfreeze-epoch` at run creation if full fine-tuning is intentional.
The YAML controls dropout, gradient accumulation, gradient clipping and the
number of ranked checkpoints (`best.pt`, `best-2.pt`, …). Each completed
training pass is recoverable during validation; an interruption in the middle
of a training pass requires replaying that epoch.

The v1 split is supported only for historical analysis or continuing a legacy
run, never for new training. For those legacy resumes explicitly repeat the
original batch size, loss, class weights and sampling mode. Their checkpoints
do not record all settings, so exact equivalence cannot be guaranteed.

Training runs through the requested total epoch count by default. Validation
still selects `best.pt`, and `latest.pt` records the most recent completed
epoch. Use `--early-stopping` to stop on a validation plateau;
`--early-stopping-patience 3` sets its patience. Use `--no-early-stopping`
to explicitly continue to the epoch target, including when resuming a run that
previously stopped early. Resume from `latest.pt` to keep optimizer and history.

If an interruption occurs during validation, resume with
`--resume checkpoints/clean-seed42/pending-validation.pt` and the original training
settings. Training updates from that epoch are already saved. Validation starts
again from its first clip. After validation completes, use `latest.pt`.

### 3. Quantitative Evaluation (`scripts/evaluate.py`)
```powershell
# Calculate accuracy, F1 score, and export confusion matrix
python scripts/evaluate.py --checkpoint checkpoints/clean-seed42/best.pt --split test --output-dir outputs/clean-seed42 --manifest outputs/clean-seed42/splits.json
```

### 4. Real-Time Inference (`scripts/infer.py`)
```powershell
# Run inference on video file
python scripts/infer.py --checkpoint checkpoints/clean-seed42/best.pt --source sample_video.mp4 --output outputs/annotated.mp4

# Run inference on live webcam stream (Press 'q' to exit)
python scripts/infer.py --checkpoint checkpoints/clean-seed42/best.pt --source 0
```

### 5. Web Monitoring Dashboard (`scripts/run_dashboard.py`)
```powershell
# Start the local dashboard
python scripts/run_dashboard.py --device cpu --port 8000
```
Open `http://127.0.0.1:8000` in your browser. If the port is unavailable, use
`--port 0` and open the URL printed by the server. The dashboard looks for
`best.pt` in `checkpoints/clean-seed42/` first, then in the legacy
`checkpoints/holdout/` and `checkpoints/holdout-seed42-retry/` directories.
Use `--checkpoint path/to/best.pt` to select another trusted checkpoint.
The base VideoMAE model needs to be downloaded once or available in the local
Hugging Face cache. Without a checkpoint, prediction controls stay disabled.

Use short, trusted videos up to 64 MB, 600 frames and 1080p. CPU processing
can take several minutes. Annotated WebM files remain in `outputs/web_uploads/`
until removed. The server deletes the original upload after processing.
Model Analytics requires a verified test report with the loaded checkpoint’s
SHA-256 digest, epoch, class order and split fingerprint. Legacy metrics without
that evidence are hidden; their historical matrix remains in the offline report. Supply
`--metrics path/to/metrics.json` if the report is stored elsewhere.
Keep this server on localhost. Only the standalone results page in
`docs/index.html` is intended for static web hosting.

**Live monitor** shows the sampled frame rate, frame count, inference latency
and ranked class scores. The image shown before you start the camera is a
standby illustration. Switching views stops capture. The last 100 activity
entries stay in the current tab unless you download the log as JSON.
**Video analysis** supports drag and drop, annotated playback and WebM download.
**Model analytics** lets you sort per-class results and save the test metrics.
The separate epoch 19 report includes an interactive confusion matrix with CSV export.

The dashboard serves its artwork and [Inter font](aura/web/static/inter-license.txt)
locally. The font is distributed under the SIL Open Font License 1.1.

### 6. Attention Maps & Publication Plots (`scripts/visualize.py`)
```powershell
# Plot measured training curves and held-out ROC/PR curves
python scripts/visualize.py --history logs/clean-seed42/history.json --predictions outputs/clean-seed42/predictions.json --output-dir outputs/clean-seed42/figures

# Generate an attention overlay for a specific video or frame directory
python scripts/visualize.py --mode attention --checkpoint checkpoints/clean-seed42/best.pt --source sample_video.mp4
```

### 7. Model Optimization & ONNX Export (`scripts/export_onnx.py`)
```powershell
# Verify the FP32 export on validation clips
python scripts/export_onnx.py --checkpoint checkpoints/clean-seed42/best.pt --verify --verify-split val --manifest outputs/clean-seed42/splits.json
```

### 8. Optional Codebase Knowledge Graph (`graphify`)
This development tool is installed separately from the runtime dependencies.
```powershell
# Rebuild the interactive knowledge graph and report
python -m graphify update .

# Query the codebase knowledge graph
python -m graphify query "How does class-balanced loss work?"
```

---

## Evaluation Status

The v2 split run trained a classifier on cached features from frozen VideoMAE.
Validation macro-F1 peaked at **0.298 at epoch 204** and ended at **0.267 at
epoch 500**. The test split contained seven Abuse and four Shooting clips.
Epoch 204 missed all of them. Predicting Normal for every test clip yielded
49.6% accuracy. The model card reports per-class results and split limitations.
[Epoch-204 results](MODEL_CARD.md#v2-split-epoch-204)

The archived epoch-19 report includes identical clips across splits. Its
INT8 export also failed verification. For a new run, select settings on
validation only. Evaluate the selected model on a separate test split and
report a majority baseline and per-class recall. [Historical results](MODEL_CARD.md#historical-test-results-for-epoch-19)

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

The AURA source uses the [MIT License](LICENSE). Obtain datasets and
third-party weights separately under their respective terms. The upstream
VideoMAE checkpoint lists a CC BY-NC 4.0 license. [VideoMAE model card](https://huggingface.co/MCG-NJU/videomae-base)
