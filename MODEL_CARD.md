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

### V2 split, epoch 204

The seed-42 v2 manifest assigns 3,582 ordered frame sequences from UCF-Crime
and Real-Life Violence to 2,506 training, 538 validation and 538 test clips.
Of 3,940 processed clips, the manifest excludes 330 ShanghaiTech clips with
unverified annotations, four clips with conflicting labels and 24 redundant
copies. The manifest verifies exact frame contents and groups by source video
ID. Later visual review found suspected shared footage under different IDs
across train/validation and train/test. Treat the reported results as
exploratory.

The CPU run trained the linear head on cached features from a frozen VideoMAE
encoder. Fresh initialization restored the pretrained attention query and
value biases. Training used batch size 1, balanced sampling and cross-entropy.
The run reached epoch 500. Validation macro-F1 selected epoch 204 at 0.2980.
At epoch 500, validation macro-F1 was 0.2672.

| Test predictor | Correct / total | Accuracy | Macro-F1 |
| --- | ---: | ---: | ---: |
| Epoch 204 | 279 / 538 | 51.86% | 0.1804 |
| Always Normal | 267 / 538 | 49.63% | 0.0553 |

| Class | Test clips | Correct | Recall |
| --- | ---: | ---: | ---: |
| Normal | 267 | 127 | 47.57% |
| Violence | 163 | 135 | 82.82% |
| Abuse | 7 | 0 | 0.00% |
| Robbery | 22 | 5 | 22.73% |
| Accident | 19 | 1 | 5.26% |
| Explosion | 4 | 0 | 0.00% |
| Burglary | 13 | 1 | 7.69% |
| Fire | 6 | 0 | 0.00% |
| Theft | 19 | 8 | 42.11% |
| Shooting | 4 | 0 | 0.00% |
| Arrest | 7 | 1 | 14.29% |
| Vandalism | 7 | 1 | 14.29% |

Accuracy was 39 of 240 (16.25%) on UCF-Crime and 240 of 298 (80.54%)
on Real-Life Violence, which contributes only Normal and Violence examples.
Several classes have fewer than ten test clips. Uniformly drawing 16 frames
across a video can miss brief events, even when the video has a correct label.
The test split also informed subsequent error analysis. Use separately collected
data for confirmation after tuning.

- Split SHA-256 `7a4cd5091ae77b17a28dac30634d02fa43a66e2e50976dbf7a93a72715d7d5c7`
- Checkpoint SHA-256 `61a25b2d4dc5a68d7a7753f006b465e2a671a1823f74114e0bcedaa334fbbdb0`

### Historical run: contaminated validation and test splits

The run through epoch 31 used a frozen VideoMAE backbone and trained its linear
classification head with balanced sampling and cross-entropy. The deterministic
video-level split contains 2,756 training, 592 validation, and 592 test clips.
Epoch 19 was selected by validation macro F1. Its validation accuracy was
56.42% and macro F1 was 0.2423.
The epoch-25 checkpoint reached 57.09% validation accuracy and 0.2262 macro F1.
Epoch 26 reached 56.59% and 0.2378 respectively. The test report predates the
end of epoch 26. The validation winner remained unchanged. The test results
are now known, so use independent data for confirmation after further tuning.
A majority-class predictor achieves 54.05% validation accuracy.
The source preview ships without trained weights.

Use Transformers 5.14.1 to load this checkpoint. A clean install of 5.27.1
rejected the saved attention key biases in all twelve encoder layers.
Keep strict checkpoint loading enabled when comparing environments.

### Historical test results for epoch 19

The original manifest had 15 pairs of identical clips across splits: eight
train/test, five train/validation and two validation/test. One identical pair
was Normal in training and Violence in test. The historical loader also lost
pretrained query and value biases in all 12 encoder layers. These numbers are
for debugging only; they cannot establish independent generalization.

The classifier correctly labeled 305 of 592 test clips. Always predicting
Normal correctly labels 320. Macro F1 gives each of the 12 classes equal weight.

| Predictor | Accuracy | Macro F1 |
| --- | ---: | ---: |
| AURA | 51.52% | 0.1615 |
| Always Normal | 54.05% | 0.0585 |

Macro precision was 0.1729 and macro recall was 0.1777. The classifier
missed every test example in five categories. Several classes have fewer
than ten examples, so their recall estimates are especially uncertain.
The [interactive confusion matrix](docs/index.html) shows all predictions
by true class. Open the downloaded HTML file in a browser.

| Class | Test clips | Correct | Recall |
| --- | ---: | ---: | ---: |
| Normal | 320 | 175 | 54.69% |
| Violence | 164 | 118 | 71.95% |
| Abuse | 7 | 0 | 0.00% |
| Robbery | 22 | 5 | 22.73% |
| Accident | 19 | 1 | 5.26% |
| Explosion | 4 | 1 | 25.00% |
| Burglary | 13 | 3 | 23.08% |
| Fire | 6 | 0 | 0.00% |
| Theft | 19 | 2 | 10.53% |
| Shooting | 4 | 0 | 0.00% |
| Arrest | 7 | 0 | 0.00% |
| Vandalism | 7 | 0 | 0.00% |

The split used seed 42. The saved test predictions match the test labels in
the split manifest. Its SHA-256 fingerprint matches the selected checkpoint.

- Split SHA-256 `b7b0d5893c37ad47d0bc520211ccc85a5a3cd556a8bbe906a25c3a970cdbe160`
- Checkpoint SHA-256 `d8e5df32ea69ef88a1789f260c743cb22c03f881501c1bc38fe128b71d7a53ab`

### Export comparison

On 12 validation clips with two CPU threads, median inference latency was
8.29 s per clip for PyTorch, 6.60 s for FP32 ONNX and 5.83 s for INT8 ONNX.
FP32 agreed on all 12 top predictions. INT8 agreed on only 8 of 12, with
maximum probability drift of 0.2299, and failed verification. Keep INT8
experimental. These measurements do not establish real-time performance.

### Historical Checkpoint (In-Sample Results)
- **Accuracy**: `68.65%`
- **Macro F1**: `12.82%`
- **Reported loss**: `0.9896`
- **Number of Fine-Tuning Epochs**: 10
- **Optimizer**: AdamW (\(lr = 5 \times 10^{-5}\), batch size = 4)

The original validation loader included training clips. Exclude those numbers
from claims about generalization. The later epoch-19 results also have the
cross-split duplicate problem described above.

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
manager.load_checkpoint("checkpoints/clean-seed42/best.pt", model)

# Run inference on video file
engine = InferenceEngine(model=model, config=config)
engine.process_video("sample_video.mp4", output_path="outputs/annotated.mp4")
```
