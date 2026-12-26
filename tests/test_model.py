from __future__ import annotations

from hashlib import sha256
import json

import pytest

from aura.model import AURAVideoMAEClassifier, ModelError

try:
    import torch
    import transformers
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False


@pytest.fixture(autouse=True)
def local_videomae(monkeypatch):
    if not HAS_DEPENDENCIES:
        return

    from transformers import VideoMAEConfig, VideoMAEForVideoClassification

    load_weights = VideoMAEForVideoClassification.from_pretrained

    def create_local(name, *, num_labels, id2label, label2id, **kwargs):
        # Keep the real Transformers loading and conversion code in this test.
        config = VideoMAEConfig(
            num_labels=num_labels, id2label=id2label, label2id=label2id,
            hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32,
            image_size=16, patch_size=8, num_frames=4,
        )
        state = VideoMAEForVideoClassification(config).state_dict()
        for layer in range(config.num_hidden_layers):
            prefix = f"videomae.encoder.layer.{layer}.attention.attention."
            if name == "native":
                state[prefix + "key.bias"].fill_(0.25)
                continue
            del state[prefix + "key.bias"]
            state[prefix + "q_bias"] = state.pop(prefix + "query.bias").fill_(layer + 1)
            state[prefix + "v_bias"] = state.pop(prefix + "value.bias").fill_(-layer - 1)
        if name == "missing":
            del state[prefix + "q_bias"]
        if name == "mismatch":
            state[prefix + "value.weight"] = torch.ones(1, 1)
        return load_weights(None, config=config, state_dict=state, **kwargs)

    monkeypatch.setattr(VideoMAEForVideoClassification, "from_pretrained", create_local)


def test_model_initialization_without_crash() -> None:
    if not HAS_DEPENDENCIES:
        with pytest.raises(ModelError):
            AURAVideoMAEClassifier(num_classes=5, freeze_backbone=True)
    else:
        model = AURAVideoMAEClassifier(num_classes=5, freeze_backbone=True)
        assert model.num_classes == 5
        assert model.freeze_backbone_flag is True


def test_clean_cli_training_resume_and_dashboard_report(tmp_path):
    """Run the real CLIs end-to-end with local, miniature VideoMAE weights."""
    from PIL import Image
    from aura.config import DatasetConfig
    from aura.web.app import AURADashboardHandler
    from scripts import evaluate, prepare_dataset, train

    config = tmp_path / "configs" / "dataset.yaml"
    config.parent.mkdir()
    config.write_text("labels: {Normal: 0, Abuse: 1}\nimage_size: 16\nclip_length: 4\n",
                      encoding="utf-8")
    for label_id, label in enumerate(("Normal", "Abuse")):
        for i in range(4):
            clip = tmp_path / "processed" / "train" / label / f"video_{label_id}_{i}"
            clip.mkdir(parents=True)
            for frame in range(4):
                Image.new("RGB", (16, 16), (120 * label_id, i, frame)).save(clip / f"{frame}.png")
            (clip / "metadata.json").write_text(json.dumps({
                "source": "fixture", "source_video_id": clip.name, "label": label,
                "label_id": label_id, "clip_length": 4, "image_size": 16,
            }), encoding="utf-8")

    manifest = tmp_path / "clean.json"
    assert prepare_dataset.main(["--config", str(config), "split", "--clean",
                                 "--manifest", str(manifest)]) == 0
    checkpoints = tmp_path / "checkpoints"
    common = ["--config", str(config), "--manifest", str(manifest), "--device", "cpu"]
    options = common + ["--checkpoint-dir", str(checkpoints), "--log-dir", str(tmp_path / "log"),
                        "--loss-type", "ce", "--class-weights", "none", "--batch-size", "1"]
    assert train.main(options + ["--epochs", "1"]) == 0
    assert train.main(options + ["--epochs", "2", "--resume", str(checkpoints / "latest.pt")]) == 0
    best = checkpoints / "best.pt"
    assert evaluate.main(common + ["--checkpoint", str(best), "--split", "test",
                                   "--output-dir", str(tmp_path)]) == 0

    handler = AURADashboardHandler.__new__(AURADashboardHandler)
    handler.dataset_config = DatasetConfig.load(config)
    handler.checkpoint_path = best
    handler.metrics_path = tmp_path / "metrics.json"
    handler.inference_engine = object()
    record = torch.load(best, weights_only=True)
    handler.checkpoint_epoch = record["epoch"]
    handler.checkpoint_sha256 = sha256(best.read_bytes()).hexdigest()
    handler.dataset_fingerprint = record["config"]["trainer"]["dataset_fingerprint"]
    assert handler._evaluation_report()["total_samples"] == 2
    handler.checkpoint_sha256 = "0" * 64
    assert "message" in handler._evaluation_report()


def test_model_freezing_and_unfreezing_logic() -> None:
    if not HAS_DEPENDENCIES:
        pytest.skip("PyTorch or Transformers not installed in current environment.")

    model = AURAVideoMAEClassifier(num_classes=3, freeze_backbone=True)
    trainable, total = model.get_trainable_parameters_count()
    assert trainable < total

    model.unfreeze_backbone()
    trainable_after, total_after = model.get_trainable_parameters_count()
    assert trainable_after == total_after

    model.freeze_backbone()
    trainable_frozen, _ = model.get_trainable_parameters_count()
    assert trainable_frozen < total_after


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="VideoMAE dependencies unavailable")
def test_videomae_matches_saved_attention_layout() -> None:
    """The epoch-19 state dict contains separate query, key and value biases."""
    model = AURAVideoMAEClassifier(num_classes=12)
    keys = model.model.state_dict()
    for layer in range(2):
        prefix = f"videomae.encoder.layer.{layer}.attention.attention."
        assert (keys[prefix + "query.bias"] == layer + 1).all()
        assert (keys[prefix + "value.bias"] == -layer - 1).all()
        assert (keys[prefix + "key.bias"] == 0).all()


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="PyTorch or Transformers not installed")
@pytest.mark.parametrize("name", ["missing", "mismatch"])
def test_partial_encoder_cannot_be_frozen(name) -> None:
    with pytest.raises(ModelError, match="Incompatible VideoMAE backbone"):
        AURAVideoMAEClassifier(pretrained_model_name_or_path=name)


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="PyTorch or Transformers not installed")
def test_native_bias_and_checkpoint_keys_survive_dropout() -> None:
    model = AURAVideoMAEClassifier(pretrained_model_name_or_path="native", dropout_rate=1.0)
    classifier = model.model.classifier
    assert (model.model.videomae.encoder.layer[0].attention.attention.key.bias == 0.25).all()
    assert set(classifier.state_dict()) == {"weight", "bias"}
    features = torch.ones(2, classifier.in_features)
    model.train()
    assert torch.equal(classifier(features), classifier.bias.expand(2, -1))
    model.eval()
    expected = torch.nn.functional.linear(features, classifier.weight, classifier.bias)
    assert torch.equal(classifier(features), expected)


@pytest.mark.skipif(not HAS_DEPENDENCIES, reason="PyTorch or Transformers not installed")
@pytest.mark.parametrize("smoothing", [0.0, 0.2])
def test_focal_probability_excludes_weights_and_smoothing(smoothing) -> None:
    model = AURAVideoMAEClassifier(
        num_classes=2, class_weights=[2.0, 1.0], loss_type="focal",
        label_smoothing=smoothing, focal_gamma=2.0,
    )
    logits = torch.tensor([[0.0, 0.0], [0.0, 1.0]], requires_grad=True)
    labels = torch.tensor([0, 1])
    ce = torch.nn.functional.cross_entropy(
        logits, labels, weight=model.class_weights_tensor,
        reduction="none", label_smoothing=smoothing,
    )
    p_true = torch.tensor([0.5, torch.sigmoid(torch.tensor(1.0)).item()])
    loss = model.compute_loss(logits, labels)
    torch.testing.assert_close(loss, ((1 - p_true).square() * ce).mean())
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_model_loss_computation_weighted_and_focal() -> None:
    if not HAS_DEPENDENCIES:
        pytest.skip("PyTorch or Transformers not installed in current environment.")

    model = AURAVideoMAEClassifier(
        num_classes=3,
        class_weights=[1.0, 2.0, 5.0],
        loss_type="weighted_ce",
    )
    assert model.class_weights_tensor is not None
    assert model.class_weights_tensor.shape == (3,)

    logits = torch.tensor([[2.0, 0.5, 0.1], [0.1, 1.5, 0.2]])
    labels = torch.tensor([0, 2])
    loss = model.compute_loss(logits, labels)
    assert loss.item() > 0.0

    # Test focal loss mode
    model_focal = AURAVideoMAEClassifier(
        num_classes=3,
        loss_type="focal",
        focal_gamma=2.0,
    )
    focal_loss = model_focal.compute_loss(logits, labels)
    assert focal_loss.item() > 0.0
