from __future__ import annotations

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

    def create_local(_name, *, num_labels, id2label, label2id, **_kwargs):
        return VideoMAEForVideoClassification(VideoMAEConfig(
            num_labels=num_labels, id2label=id2label, label2id=label2id,
            hidden_size=16, num_hidden_layers=2, num_attention_heads=4, intermediate_size=32,
            image_size=16, patch_size=8, num_frames=4,
        ))

    monkeypatch.setattr(VideoMAEForVideoClassification, "from_pretrained", create_local)


def test_model_initialization_without_crash() -> None:
    if not HAS_DEPENDENCIES:
        with pytest.raises(ModelError):
            AURAVideoMAEClassifier(num_classes=5, freeze_backbone=True)
    else:
        model = AURAVideoMAEClassifier(num_classes=5, freeze_backbone=True)
        assert model.num_classes == 5
        assert model.freeze_backbone_flag is True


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
        for projection in ("query", "key", "value"):
            assert f"videomae.encoder.layer.{layer}.attention.attention.{projection}.bias" in keys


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
