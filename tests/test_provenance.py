from types import SimpleNamespace

import pytest
import torch

from aura.provenance import LEGACY_LABELS, validate_checkpoint
from aura.training import CheckpointManager, Trainer
from scripts.train import check_run_paths, legacy_resume_defaults
from tests.test_training_controls import Tiny, batches


def test_legacy_resume_preserves_optimizer_and_effective_defaults():
    state = {"optimizer_state_dict": {"param_groups": [{"lr": 0.002, "weight_decay": 0.02}]}}
    defaults = {"max_grad_norm": 1.0, "dropout_rate": 0.1}
    with pytest.raises(ValueError, match="learning rate"):
        legacy_resume_defaults(state, defaults, 0.01)
    assert legacy_resume_defaults(state, defaults, None) == 0.002
    assert defaults["weight_decay"] == 0.02
    assert defaults["max_grad_norm"] is None
    assert defaults["dropout_rate"] == 0.0
    assert defaults["gradient_accumulation_steps"] == 1


def test_checkpoint_rejects_label_order_and_geometry_changes(tmp_path):
    manager = CheckpointManager(tmp_path)
    layer = torch.nn.Linear(1, 2)
    layer.config = SimpleNamespace(id2label={0: "Normal", 1: "Abuse"}, num_frames=16, image_size=224)
    wrapper = SimpleNamespace(model=layer)
    path = manager.save_checkpoint("sample.pt", wrapper)
    result = manager.load_checkpoint(path, wrapper)
    assert len(result["checkpoint_sha256"]) == 64
    layer.config.id2label = {0: "Abuse", 1: "Normal"}
    with pytest.raises(ValueError, match="label order"):
        manager.load_checkpoint(path, wrapper)
    layer.config.id2label = dict(enumerate(LEGACY_LABELS))
    validate_checkpoint(wrapper, None)
    layer.config.num_frames = 12
    with pytest.raises(ValueError, match="dimensions"):
        validate_checkpoint(wrapper, None)


def test_resume_rejects_settings_drift_without_overwriting_best(tmp_path):
    kwargs = dict(train_dataloader=batches(), val_dataloader=batches(),
                  checkpoint_dir=tmp_path, log_dir=tmp_path / "logs", epochs=1)
    Trainer(Tiny(), experiment={"loss": "ce"}, **kwargs).fit()
    original = (tmp_path / "best.pt").read_bytes()
    with pytest.raises(ValueError, match="Existing run"):
        check_run_paths(tmp_path, tmp_path / "logs", None)
    other = Trainer(Tiny(), experiment={"loss": "focal"}, learning_rate=0.02, **kwargs)
    try:
        with pytest.raises(ValueError, match="learning_rate, loss"):
            other.resume(tmp_path / "latest.pt")
    finally:
        if other.writer is not None:
            other.writer.close()
    assert (tmp_path / "best.pt").read_bytes() == original
