"""An interrupted validation must not discard completed optimizer updates."""

import pytest

from aura.state import TrainingState
from aura.training import MetricsSummary, PENDING_VALIDATION_CHECKPOINT, Trainer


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


def test_resume_past_plateau_reaches_requested_epoch_target(tmp_path, monkeypatch):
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
        "train_dataloader": batches, "val_dataloader": batches,
        "checkpoint_dir": tmp_path / "checkpoints", "log_dir": tmp_path / "logs",
        "early_stopping_patience": 1, "dataset_fingerprint": "fixture",
    }
    plateau = MetricsSummary(1.0, 0.5, 2, 0.0, 0.25)
    initial = Trainer(Classifier(), epochs=5, **setup)
    monkeypatch.setattr(initial, "validate", lambda: plateau)
    history = initial.fit()["history"]
    assert [row["epoch"] for row in history] == [1, 2]
    assert initial.state == TrainingState.EARLY_STOPPED
    best = setup["checkpoint_dir"] / "best.pt"
    best_before = best.read_bytes()

    resumed = Trainer(Classifier(), epochs=5, early_stopping_enabled=False, **setup)
    start = resumed.resume(setup["checkpoint_dir"] / "latest.pt")
    assert start == 3
    assert resumed.early_stopping.counter == 1
    monkeypatch.setattr(resumed, "validate", lambda: plateau)
    summary = resumed.fit(start)
    assert [row["epoch"] for row in summary["history"]] == [1, 2, 3, 4, 5]
    assert resumed.state == TrainingState.COMPLETED
    assert resumed.early_stopping.counter == 4
    assert best.read_bytes() == best_before
    assert torch.load(setup["checkpoint_dir"] / "latest.pt", weights_only=True)["epoch"] == 5
