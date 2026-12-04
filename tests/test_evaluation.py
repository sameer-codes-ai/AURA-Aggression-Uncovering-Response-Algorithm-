from __future__ import annotations

from pathlib import Path

import pytest

from aura.evaluation import EvaluationMetrics, compute_metrics, save_evaluation_report


def test_compute_metrics_basic() -> None:
    y_true = [0, 0, 1, 1, 2]
    y_pred = [0, 0, 1, 2, 2]
    target_names = ["Normal", "Violence", "Abuse"]

    metrics = compute_metrics(y_true, y_pred, target_names=target_names)

    assert metrics.total_samples == 5
    assert metrics.accuracy == 0.8
    assert metrics.precision_macro > 0.0
    assert metrics.recall_macro > 0.0
    assert metrics.f1_macro > 0.0


def test_save_evaluation_report(tmp_path: Path) -> None:
    metrics = EvaluationMetrics(
        accuracy=0.85,
        precision_macro=0.83,
        recall_macro=0.82,
        f1_macro=0.825,
        confusion_matrix=[[5, 1], [1, 5]],
        classification_report_text="Synthetic Report",
        total_samples=12,
    )
    target_names = ["Normal", "Violence"]

    saved = save_evaluation_report(metrics, tmp_path, target_names=target_names)

    assert "metrics_json" in saved
    assert saved["metrics_json"].is_file()
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "classification_report.txt").is_file()


def test_eval_preserves_labels_and_scores_on_partial_taxonomy() -> None:
    metrics = compute_metrics(
        [2, 3], [2, 2],
        [[0.05, 0.05, 0.80, 0.10], [0.05, 0.05, 0.60, 0.30]],
        ["A", "B", "C", "D"],
    )
    assert metrics.confusion_labels == ["A", "B", "C", "D"]
    assert metrics.confusion_matrix[3][2] == 1
    assert metrics.roc_auc_per_class == {"C": 1.0, "D": 1.0}
    assert metrics.f1_macro == pytest.approx(sum(metrics.f1_per_class.values()) / 4)
