"""An interrupted validation must not discard completed optimizer updates."""

import pytest

from aura.training import PENDING_VALIDATION_CHECKPOINT, Trainer


def test_resume_pending_validation_without_retraining(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(1, 2)

        def forward(self, pixel_values, labels):
            logits = self.head(pixel_values)
            return {"logits": logits, "loss": torch.nn.functional.cross_entropy(logits, labels)}

    batches = [{"pixel_values": torch.tensor([[0.0], [1.0]]), "labels": torch.tensor([0, 1])}]
    setup = {
        "train_dataloader": batches,
        "val_dataloader": batches,
        "epochs": 1,
        "checkpoint_dir": tmp_path / "checkpoints",
        "log_dir": tmp_path / "logs",
        "dataset_fingerprint": "fixture",
    }
    first = Trainer(Classifier(), **setup)

    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(first, "validate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        first.fit()

    pending = setup["checkpoint_dir"] / PENDING_VALIDATION_CHECKPOINT
    assert pending.is_file()
    assert not (setup["checkpoint_dir"] / "latest.pt").exists()

    resumed = Trainer(Classifier(), **setup)

    def unexpected_training(_epoch):
        pytest.fail("Training ran again even though the pending checkpoint contains its result.")

    monkeypatch.setattr(resumed, "train_epoch", unexpected_training)
    start = resumed.resume(pending)
    assert start == 1
    assert resumed.optimizer.state[resumed.model.head.weight]["step"].item() == 1
    summary = resumed.fit(start)
    assert [row["epoch"] for row in summary["history"]] == [1]
    assert summary["history"][0]["val_loss"] is not None
    assert (setup["checkpoint_dir"] / "latest.pt").is_file()
    assert not pending.exists()
