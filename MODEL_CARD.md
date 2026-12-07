# Model Card: AURA VideoMAE Aggression Classifier

## Model Details
- **Model Name**: AURA VideoMAE Classifier
- **Model Architecture**: Vision Transformer (ViT-Base) Video Masked Autoencoder with linear classification head
- **Base Pretrained Model**: `MCG-NJU/videomae-base` (Hugging Face Transformers)
- **Primary Task**: Video Action Recognition & Anomaly Classification
- **Input Format**: 16 RGB video frames of spatial resolution \(224 \times 224\) pixels (`pixel_values`: `[batch_size, 16, 3, 224, 224]`)
- **Output Classes (12)**: `Normal`, `Violence`, `Abuse`, `Robbery`, `Accident`, `Explosion`, `Burglary`, `Fire`, `Theft`, `Shooting`, `Arrest`, `Vandalism`

---

## Performance & Evaluation

### Isolated validation split

The available epoch-1 checkpoint achieved **30.07% accuracy** and **0.0962 macro
F1** on 592 validation clips across 12 classes. A majority-class predictor
would achieve 54.05% validation accuracy. Training stopped during epoch 2 and
test results are pending. The source preview ships without trained weights.

### Historical Checkpoint (In-Sample Results)
- **Accuracy**: `68.65%`
- **Macro F1**: `12.82%`
- **Reported loss**: `0.9896`
- **Number of Fine-Tuning Epochs**: 10
- **Optimizer**: AdamW (\(lr = 5 \times 10^{-5}\), batch size = 4)

The original validation loader included training clips. Held-out performance
requires a fresh training run using the split manifest and a separate test evaluation.

---

## Intended Uses & Limitations

### Intended Uses
- Research and controlled demonstrations of video clip classification.
- Evaluating CPU inference and numerical agreement between PyTorch and ONNX Runtime.

### Limitations
- **Lighting & Occlusion**: Performance may degrade under extreme low-light surveillance conditions or heavy camera lens occlusion.
- **Use limitations**: Limit use to research and controlled demonstrations. Avoid automated alerts, enforcement decisions, and safety-critical monitoring. Deployment in new settings requires independent testing for false positives, missed events, and uneven performance across environments.

---

## Inference Example (Python API)

```python
from aura.config import DatasetConfig
from aura.inference import InferenceEngine
from aura.model import AURAVideoMAEClassifier
from aura.training import CheckpointManager

# Load configuration and model
config = DatasetConfig.load("configs/dataset.yaml")
model = AURAVideoMAEClassifier(
    num_classes=len(config.labels),
    id2label={v: k for k, v in config.labels.items()},
    label2id=config.labels,
)
manager = CheckpointManager("checkpoints")
manager.load_checkpoint("checkpoints/holdout/best.pt", model)

# Run inference on video file
engine = InferenceEngine(model=model, config=config)
engine.process_video("sample_video.mp4", output_path="outputs/annotated.mp4")
```
