from __future__ import annotations

from pathlib import Path

import pytest

from aura.training import CheckpointManager, EarlyStopping, MetricsTracker


def test_early_stopping_min_mode() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.01, mode="min")

    assert stopper.step(1.0) is True  # Best: 1.0
    assert stopper.step(0.95) is True  # Best: 0.95 (improved > 0.01)
    assert stopper.should_stop is False

    assert stopper.step(0.949) is False  # Counter = 1
    assert stopper.should_stop is False

    assert stopper.step(0.950) is False  # Counter = 2
    assert stopper.should_stop is True


def test_early_stopping_max_mode() -> None:
    stopper = EarlyStopping(patience=2, min_delta=0.05, mode="max")

    assert stopper.step(0.5) is True  # Best: 0.5
    assert stopper.step(0.6) is True  # Best: 0.6
    assert stopper.step(0.62) is False  # Counter = 1 (< 0.05 increase)
    assert stopper.step(0.61) is False  # Counter = 2
    assert stopper.should_stop is True


def test_disabled_early_stopping_keeps_tracking_best_metric() -> None:
    stopper = EarlyStopping(patience=3, mode="max", enabled=False)
    assert stopper.step(0.25) is True
    stopper.counter = 11  # Restored from an earlier run.
    assert stopper.step(0.23) is False
    assert stopper.counter == 12
    assert not stopper.should_stop
    assert stopper.step(0.27) is True
    assert stopper.best_score == 0.27
    assert stopper.counter == 0


def test_cli_fixed_epoch_default_and_overrides() -> None:
    from scripts.train import build_parser, load_train_settings

    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.early_stopping is None
    assert load_train_settings(defaults.train_config)["early_stopping_enabled"] is False
    assert parser.parse_args(["--early-stopping"]).early_stopping is True
    assert parser.parse_args(["--no-early-stopping"]).early_stopping is False


def test_checkpoint_manager_save(tmp_path: Path) -> None:
    manager = CheckpointManager(tmp_path)
    checkpoint_file = manager.save_checkpoint(
        "test_ckpt.pt", model=None, epoch=1, metrics={"val_loss": 0.5}
    )

    assert checkpoint_file.is_file()


def test_metrics_tracker() -> None:
    tracker = MetricsTracker()
    assert tracker.get_summary().total_samples == 0

    tracker.update(loss=0.5, logits=[], labels=[0, 1])
    summary = tracker.get_summary()
    assert summary.total_samples == 2
    assert summary.loss == 0.5


def test_trainer_learning_rate_propagation(tmp_path: Path) -> None:
    from aura.training import Trainer

    class DummyModel:
        def __init__(self) -> None:
            self.p = None

    trainer = Trainer(
        model=DummyModel(),
        train_dataloader=[],
        learning_rate=1e-4,
        weight_decay=0.05,
        checkpoint_dir=tmp_path / "checkpoints",
        log_dir=tmp_path / "logs",
    )
    assert trainer.learning_rate == 1e-4
    assert trainer.weight_decay == 0.05
    if trainer.writer is not None:
        trainer.writer.close()
