from __future__ import annotations

from pathlib import Path

from aura.visualization import AttentionVisualizer, plot_roc_pr_curves, plot_training_history


def test_attention_visualizer_initialization() -> None:
    class DummyModel:
        def eval(self) -> None:
            pass

    viz = AttentionVisualizer(model=DummyModel(), device="cpu")
    assert viz.device.type == "cpu"


def test_plot_training_history(tmp_path: Path) -> None:
    history = [
        {"epoch": 1, "train_loss": 0.5, "train_acc": 0.8, "val_loss": 0.4, "val_acc": 0.85},
        {"epoch": 2, "train_loss": 0.3, "train_acc": 0.9, "val_loss": 0.35, "val_acc": 0.88},
    ]

    out_files = plot_training_history(history, tmp_path)
    if out_files:
        assert "training_curves_png" in out_files
        assert out_files["training_curves_png"].is_file()


def test_plot_roc_pr_curves(tmp_path: Path) -> None:
    y_true = [0, 0, 1, 1]
    y_probs = [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]
    names = ["Normal", "Violence"]

    out_files = plot_roc_pr_curves(y_true, y_probs, target_names=names, output_dir=tmp_path)
    if out_files:
        assert "roc_curves_png" in out_files
        assert out_files["roc_curves_png"].is_file()
