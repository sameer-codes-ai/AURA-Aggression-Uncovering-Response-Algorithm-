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
