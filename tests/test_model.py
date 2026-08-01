from __future__ import annotations

import pytest

from aura.model import AURAVideoMAEClassifier, ModelError

try:
    import torch
    import transformers
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False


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
