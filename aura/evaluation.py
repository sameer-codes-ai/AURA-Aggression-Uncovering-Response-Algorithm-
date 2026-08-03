"""Evaluation metrics calculation, confusion matrix generation, and reporting for AURA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from aura.dataset import AURAVideoDataset, create_dataloader

LOGGER = logging.getLogger(__name__)

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support, roc_auc_score
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    _MATPLOTLIB_AVAILABLE = False

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False


@dataclass
class EvaluationMetrics:
    """Dataclass holding aggregate and per-class evaluation metrics."""

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_per_class: dict[str, float] = field(default_factory=dict)
    recall_per_class: dict[str, float] = field(default_factory=dict)
    f1_per_class: dict[str, float] = field(default_factory=dict)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    classification_report_text: str = ""
    roc_auc_macro: float | None = None
    total_samples: int = 0
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics to a JSON-serializable dictionary."""
        return {
            "accuracy": self.accuracy,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "f1_macro": self.f1_macro,
            "precision_per_class": self.precision_per_class,
            "recall_per_class": self.recall_per_class,
            "f1_per_class": self.f1_per_class,
            "confusion_matrix": self.confusion_matrix,
            "roc_auc_macro": self.roc_auc_macro,
            "total_samples": self.total_samples,
            "duration_seconds": self.duration_seconds,
        }


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_probs: Sequence[Sequence[float]] | None = None,
    target_names: Sequence[str] | None = None,
    duration_seconds: float = 0.0,
) -> EvaluationMetrics:
    """Compute classification metrics including Accuracy, Precision, Recall, F1, and Confusion Matrix."""
    total_samples = len(y_true)
    if total_samples == 0:
        return EvaluationMetrics(
            accuracy=0.0,
            precision_macro=0.0,
            recall_macro=0.0,
            f1_macro=0.0,
            total_samples=0,
            duration_seconds=duration_seconds,
        )

    if not _SKLEARN_AVAILABLE:
        correct = sum(t == p for t, p in zip(y_true, y_pred))
        acc = correct / total_samples
        return EvaluationMetrics(
            accuracy=acc,
            precision_macro=acc,
            recall_macro=acc,
            f1_macro=acc,
            classification_report_text=f"Accuracy: {acc:.4f} (scikit-learn not available)",
            total_samples=total_samples,
            duration_seconds=duration_seconds,
        )

    y_t = list(y_true)
    y_p = list(y_pred)

    unique_labels = sorted(list(set(y_t) | set(y_p)))
    if target_names is None:
        names = [f"Class_{lbl}" for lbl in unique_labels]
    else:
        names = [target_names[lbl] if lbl < len(target_names) else f"Class_{lbl}" for lbl in unique_labels]

    acc = float(accuracy_score(y_t, y_p))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_t, y_p, average="macro", zero_division=0
    )
    prec_per_class, rec_per_class, f1_per_class, _ = precision_recall_fscore_support(
        y_t, y_p, average=None, labels=unique_labels, zero_division=0
    )

    cm = confusion_matrix(y_t, y_p, labels=unique_labels).tolist()
    report_str = classification_report(
        y_t, y_p, labels=unique_labels, target_names=names, zero_division=0
    )

    roc_auc: float | None = None
    if y_probs is not None and len(unique_labels) > 1 and _NUMPY_AVAILABLE:
        try:
            probs_arr = np.array(y_probs)
            if probs_arr.ndim == 2 and probs_arr.shape[1] > 1:
                if probs_arr.shape[1] == 2:
                    roc_auc = float(roc_auc_score(y_t, probs_arr[:, 1]))
                else:
                    roc_auc = float(roc_auc_score(y_t, probs_arr, multi_class="ovr", average="macro"))
        except Exception as err:
            LOGGER.debug("ROC-AUC computation skipped: %s", err)

    p_dict = {name: float(p) for name, p in zip(names, prec_per_class)}
    r_dict = {name: float(r) for name, r in zip(names, rec_per_class)}
    f1_dict = {name: float(f) for name, f in zip(names, f1_per_class)}

    return EvaluationMetrics(
        accuracy=acc,
        precision_macro=float(prec_macro),
        recall_macro=float(rec_macro),
        f1_macro=float(f1_macro),
        precision_per_class=p_dict,
        recall_per_class=r_dict,
        f1_per_class=f1_dict,
        confusion_matrix=cm,
        classification_report_text=report_str,
        roc_auc_macro=roc_auc,
        total_samples=total_samples,
        duration_seconds=duration_seconds,
    )


def save_evaluation_report(
    metrics: EvaluationMetrics,
    output_dir: str | Path,
    target_names: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Save metrics.json, classification_report.txt, and confusion_matrix.png to output directory."""
    target = Path(output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)

    saved_files: dict[str, Path] = {}

    # Save metrics JSON
    json_path = target / "metrics.json"
    json_path.write_text(json.dumps(metrics.to_dict(), indent=2), encoding="utf-8")
    saved_files["metrics_json"] = json_path

    # Save classification report text
    report_path = target / "classification_report.txt"
    report_path.write_text(metrics.classification_report_text, encoding="utf-8")
    saved_files["report_txt"] = report_path

    # Save confusion matrix plot if matplotlib is available
    if _MATPLOTLIB_AVAILABLE and metrics.confusion_matrix:
        try:
            fig, ax = plt.subplots(figsize=(8, 6))
            cm_arr = np.array(metrics.confusion_matrix) if _NUMPY_AVAILABLE else metrics.confusion_matrix
            im = ax.imshow(cm_arr, interpolation="nearest", cmap=plt.cm.Blues)
            ax.figure.colorbar(im, ax=ax)

            if target_names and len(target_names) == len(metrics.confusion_matrix):
                labels = list(target_names)
            else:
                labels = [str(i) for i in range(len(metrics.confusion_matrix))]

            ax.set(
                xticks=np.arange(cm_arr.shape[1]) if _NUMPY_AVAILABLE else list(range(len(labels))),
                yticks=np.arange(cm_arr.shape[0]) if _NUMPY_AVAILABLE else list(range(len(labels))),
                xticklabels=labels,
                yticklabels=labels,
                title="Confusion Matrix",
                ylabel="True Label",
                xlabel="Predicted Label",
            )
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

            # Annotate values inside matrix
            thresh = cm_arr.max() / 2.0 if _NUMPY_AVAILABLE and hasattr(cm_arr, "max") else 1
            for i in range(len(labels)):
                for j in range(len(labels)):
                    val = cm_arr[i][j] if isinstance(cm_arr, list) else cm_arr[i, j]
                    ax.text(
                        j, i, format(val, "d"),
                        ha="center", va="center",
                        color="white" if val > thresh else "black"
                    )
            fig.tight_layout()
            cm_path = target / "confusion_matrix.png"
            plt.savefig(cm_path, dpi=300)
            plt.close(fig)
            saved_files["confusion_matrix_png"] = cm_path
        except Exception as error:
            LOGGER.warning("Could not generate confusion matrix plot: %s", error)

    LOGGER.info("Evaluation report saved to: %s", target)
    return saved_files


class Evaluator:
    """Model evaluator for testing and validation splits."""

    def __init__(
        self,
        model: Any,
        dataloader: Any,
        device: str = "cpu",
        target_names: Sequence[str] | None = None,
    ) -> None:
        self.model = model
        self.dataloader = dataloader
        self.device = torch.device(device) if _TORCH_AVAILABLE else "cpu"
        self.target_names = target_names

    def evaluate(self) -> EvaluationMetrics:
        """Run evaluation loop and compute complete metrics."""
        y_true: list[int] = []
        y_pred: list[int] = []
        y_probs: list[list[float]] = []

        start_time = time.time()

        if hasattr(self.model, "eval"):
            self.model.eval()

        if _TORCH_AVAILABLE:
            import torch.nn.functional as F

            dataloader_iter = (
                tqdm(self.dataloader, desc="Evaluating Dataset Split", unit="batch", leave=False)
                if _TQDM_AVAILABLE
                else self.dataloader
            )

            with torch.no_grad():
                for batch in dataloader_iter:
                    pixel_values = batch["pixel_values"].to(self.device)
                    labels = batch["labels"].to(self.device)

                    outputs = self.model(pixel_values=pixel_values, labels=labels)
                    logits = outputs["logits"]
                    probs = F.softmax(logits, dim=-1)

                    preds = torch.argmax(logits, dim=-1)

                    y_true.extend(labels.cpu().tolist())
                    y_pred.extend(preds.cpu().tolist())
                    y_probs.extend(probs.cpu().tolist())

        duration = time.time() - start_time
        return compute_metrics(
            y_true, y_pred, y_probs=y_probs, target_names=self.target_names, duration_seconds=duration
        )
