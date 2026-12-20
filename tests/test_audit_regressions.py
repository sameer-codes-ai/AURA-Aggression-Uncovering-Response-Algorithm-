"""Regression checks for the data, training and serving defects found in the audit."""

import base64
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import pytest

from aura.config import DatasetConfig
from aura.dataset_sources import DatasetLayoutError, iter_all_samples
from aura.inference import PredictionResult
from aura.optimization import OptimizationError, verify_logits
from aura.training import Trainer
from aura.web.app import AURADashboardHandler, MAX_VIDEO_BYTES, RequestError


def test_shanghaitech_uses_video_labels_and_skips_unannotated_clips(tmp_path: Path) -> None:
    configs = tmp_path / "configs"
    configs.mkdir()
    config_path = configs / "dataset.yaml"
    config_path.write_text(
        "labels: {Normal: 0, Violence: 1}\n"
        "label_aliases: {assault: Violence}\n"
        "sources:\n"
        "  campus:\n"
        "    type: shanghaitech_frames\n"
        "    path: campus\n"
        "    labels_file: labels.csv\n",
        encoding="utf-8",
    )
    for video_id in ("01_001", "01_002"):
        frames = tmp_path / "campus" / video_id / "frames"
        frames.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(frames / "000001.jpg")
    config = DatasetConfig.load(config_path)
    with pytest.raises(DatasetLayoutError, match="labels CSV not found"):
        list(iter_all_samples(config, ["campus"]))
    (tmp_path / "labels.csv").write_text("video_id,label\n01_001,Assault\n", encoding="utf-8")
    samples = list(iter_all_samples(config, ["campus"]))
    assert [(item.video_id, item.label) for item in samples] == [("01_001", "Violence")]


def test_resume_restores_unfrozen_optimizer_and_history(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")

    class ClipClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(1, 1).requires_grad_(False)
            self.head = torch.nn.Linear(1, 2)

        def unfreeze_backbone(self):
            self.backbone.requires_grad_(True)

        def forward(self, pixel_values, labels):
            logits = self.head(self.backbone(pixel_values))
            return {"logits": logits, "loss": torch.nn.functional.cross_entropy(logits, labels)}

    batches = [{"pixel_values": torch.tensor([[0.0], [1.0]]), "labels": torch.tensor([0, 1])}]
    kwargs = {"train_dataloader": batches, "val_dataloader": batches, "unfreeze_epoch": 2,
              "monitor_metric": "val_loss", "dataset_fingerprint": "fixture",
              "checkpoint_dir": tmp_path / "checkpoints", "log_dir": tmp_path / "logs"}
    Trainer(ClipClassifier(), epochs=2, **kwargs).fit()
    model = ClipClassifier()
    resumed = Trainer(model, epochs=3, **kwargs)
    start = resumed.resume(tmp_path / "checkpoints" / "latest.pt")
    assert start == 3
    assert model.backbone.weight.requires_grad
    assert resumed.optimizer.state[model.head.weight]["step"].item() == 2
    assert resumed.early_stopping.best_score is not None
    assert [row["epoch"] for row in resumed.fit(start)["history"]] == [1, 2, 3]


def test_multipart_preserves_suffix_and_rejects_oversized_body() -> None:
    payload = b"example binary suffix--\r\n"
    request = AURADashboardHandler.__new__(AURADashboardHandler)
    body = (b'--aura\r\nContent-Disposition: form-data; name="video"; filename="clip.mp4"'
            b'\r\n\r\n' + payload + b'\r\n--aura--\r\n')
    request.headers = {"Content-Length": str(len(body))}
    request.rfile = BytesIO(body)
    assert request._parse_multipart_video("multipart/form-data; boundary=aura") == ("clip.mp4", payload)
    request.headers["Content-Length"] = str(MAX_VIDEO_BYTES + 16 * 1024 + 1)
    with pytest.raises(RequestError) as exc:
        request._parse_multipart_video("multipart/form-data; boundary=aura")
    assert exc.value.status == 413


def test_browser_clip_accepts_valid_jpeg_and_returns_prediction() -> None:
    image_bytes = BytesIO()
    Image.new("RGB", (8, 8)).save(image_bytes, format="JPEG")
    body = json.dumps({"frames": [base64.b64encode(image_bytes.getvalue()).decode()]}).encode()
    request = AURADashboardHandler.__new__(AURADashboardHandler)
    request.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
    request.rfile = BytesIO(body)
    engine = SimpleNamespace(clip_length=1, image_size=8, predict_clip=lambda images:
                             PredictionResult(0, "Normal", 0.5, {"Normal": 0.5}))
    assert request._predict_browser_clip(engine)["class_name"] == "Normal"


def test_onnx_parity_rejects_disagreement() -> None:
    np = pytest.importorskip("numpy")
    logits = np.asarray([[0.0, 2.0], [3.0, 1.0]])
    assert verify_logits(logits, logits)["top1_agreement"] == 1
    for quantized in (False, True):
        with pytest.raises(OptimizationError, match="parity failed"):
            verify_logits(logits, logits[:, ::-1], quantized=quantized)
