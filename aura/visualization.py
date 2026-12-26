"""Self-attention map visualizers, training curves, and publication figures for AURA."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Sequence

from PIL import Image

from aura.preprocessing import uniform_indices

LOGGER = logging.getLogger(__name__)

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    import cv2
    _OPENCV_AVAILABLE = True
except ImportError:
    _OPENCV_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MATPLOTLIB_AVAILABLE = True
except ImportError:
    _MATPLOTLIB_AVAILABLE = False

try:
    from sklearn.metrics import precision_recall_curve, roc_curve, auc
    from sklearn.preprocessing import label_binarize
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False


class AttentionVisualizer:
    """Extracts and overlays VideoMAE self-attention maps onto video frame clips."""

    def __init__(self, model: Any, device: str = "cpu") -> None:
        self.model = model
        self.device = torch.device(device) if _TORCH_AVAILABLE else "cpu"
        self.attention_weights: Any | None = None

        if hasattr(self.model, "eval"):
            self.model.eval()

    def _register_hooks(self) -> list[Any]:
        """Capture final-layer mean attention received by each tubelet."""
        try:
            classifier = self.model.model.model
            final_layer = classifier.videomae.encoder.layer[-1].attention.attention
        except AttributeError as error:
            raise ValueError("Attention visualization requires a VideoMAE inference engine.") from error

        def hook(module: Any, inputs: Any) -> None:
            tokens = inputs[0]
            query, key = module.query(tokens), module.key(tokens)
            # Older VideoMAE versions store the query bias outside the projection.
            if module.query.bias is None and getattr(module, "q_bias", None) is not None:
                query = query + module.q_bias
            heads = module.num_attention_heads
            depth = module.attention_head_size
            query = query.reshape(1, -1, heads, depth).transpose(1, 2).float()
            key = key.reshape(1, -1, heads, depth).transpose(1, 2).float()
            received = torch.zeros(key.shape[-2], device=key.device)
            for chunk in query.split(196, dim=-2):
                scores = (chunk @ key.transpose(-1, -2)) * depth ** -0.5
                received += scores.softmax(dim=-1).sum(dim=(0, 1, 2))
            self.attention_weights = (received / (query.shape[-2] * heads)).cpu().numpy()

        return [final_layer.register_forward_pre_hook(hook)]

    def generate_attention_clip(
        self,
        frames: Sequence[Image.Image | np.ndarray],
        output_path: str | Path | None = None,
    ) -> list[np.ndarray]:
        """Generate video frame sequence with overlaid VideoMAE self-attention heatmaps."""
        if not (_NUMPY_AVAILABLE and _OPENCV_AVAILABLE and _TORCH_AVAILABLE):
            raise RuntimeError("NumPy, PyTorch and OpenCV are required for attention visualization.")
        if not frames:
            raise ValueError("Attention visualization requires at least one readable frame.")
        frames = [frames[index] for index in uniform_indices(len(frames), self.model.clip_length)]

        self.attention_weights = None
        hooks = self._register_hooks()
        try:
            self.model.predict_clip(frames)
        finally:
            for hook in hooks:
                hook.remove()

        config = self.model.model.model.config
        tubelet = config.tubelet_size
        patch = config.patch_size
        patch_h, patch_w = (patch, patch) if isinstance(patch, int) else patch
        grid = (len(frames) // tubelet, self.model.image_size // patch_h, self.model.image_size // patch_w)
        if self.attention_weights is None or self.attention_weights.size != np.prod(grid):
            raise ValueError("VideoMAE attention did not match the configured tubelet grid.")
        masks = self.attention_weights.reshape(grid)
        span = float(masks.max() - masks.min())
        masks = (masks - masks.min()) / span if span > 0 else np.zeros_like(masks)
        annotated_frames: list[np.ndarray] = []
        frames_iter = (
            tqdm(enumerate(frames), total=len(frames), desc="Rendering Attention Heatmaps", unit="frame")
            if _TQDM_AVAILABLE
            else enumerate(frames)
        )

        for idx, frame in frames_iter:
            if isinstance(frame, Image.Image):
                img_arr = cv2.cvtColor(np.array(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
            else:
                img_arr = frame.copy()

            h, w, _ = img_arr.shape

            mask = cv2.resize(masks[idx // tubelet], (w, h))
            mask_norm = (mask.clip(0, 1) * 255).astype(np.uint8)
            heatmap = cv2.applyColorMap(mask_norm, cv2.COLORMAP_JET)

            blended = cv2.addWeighted(img_arr, 0.65, heatmap, 0.35, 0)
            cv2.putText(blended, f"Attention Map Frame #{idx+1}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            annotated_frames.append(blended)

        if output_path and annotated_frames:
            out_file = Path(output_path).resolve()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, 10.0, (annotated_frames[0].shape[1], annotated_frames[0].shape[0]))
            try:
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open attention video output: {out_file}")
                for f in annotated_frames:
                    if f.shape != annotated_frames[0].shape:
                        f = cv2.resize(f, (annotated_frames[0].shape[1], annotated_frames[0].shape[0]))
                    writer.write(f)
            finally:
                writer.release()
            LOGGER.info("Saved attention heatmap clip to: %s", out_file)

        return annotated_frames


def plot_training_history(history: list[dict[str, Any]], output_dir: str | Path) -> dict[str, Path]:
    """Plot publication-quality Train/Val Loss and Accuracy curves across epochs."""
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    out_files: dict[str, Path] = {}

    if not _MATPLOTLIB_AVAILABLE:
        LOGGER.warning("Matplotlib ('matplotlib') is not installed in environment. Training plot skipped. Run: pip install matplotlib")
        return out_files
    if not history:
        LOGGER.warning("Training history list is empty. Training plot skipped.")
        return out_files

    epochs = [item.get("epoch", idx + 1) for idx, item in enumerate(history)]
    train_loss = [item.get("train_loss", 0.0) for item in history]
    val_loss = [item.get("val_loss") for item in history]
    train_acc = [item.get("train_acc", 0.0) for item in history]
    val_acc = [item.get("val_acc") for item in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # Plot Loss
    ax1.plot(epochs, train_loss, 'o-', color='#38bdf8', label='Train Loss', linewidth=2)
    loss_title = "VideoMAE Training Loss"
    if any(value is not None for value in val_loss):
        ax1.plot(epochs, val_loss, 's--', color='#ef4444', label='Val Loss', linewidth=2)
        loss_title = "VideoMAE Training & Validation Loss"
    ax1.set_title(loss_title, fontsize=14, fontweight='bold', pad=12)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Loss', fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(frameon=True)

    # Plot Accuracy
    ax2.plot(epochs, [a * 100 for a in train_acc], 'o-', color='#22c55e', label='Train Accuracy', linewidth=2)
    if any(value is not None for value in val_acc):
        percentages = [None if value is None else value * 100 for value in val_acc]
        ax2.plot(epochs, percentages, 's--', color='#f59e0b', label='Val Accuracy', linewidth=2)
    ax2.set_title('VideoMAE Classification Accuracy (%)', fontsize=14, fontweight='bold', pad=12)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(frameon=True)

    fig.tight_layout()

    # Save PNG and PDF (Vector format for research papers)
    png_path = target_dir / "training_curves.png"
    pdf_path = target_dir / "training_curves.pdf"
    plt.savefig(png_path, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_path, bbox_inches='tight')
    plt.close(fig)

    out_files["training_curves_png"] = png_path
    out_files["training_curves_pdf"] = pdf_path
    LOGGER.info("Saved publication training curves to: %s", target_dir)
    return out_files


def plot_roc_pr_curves(
    y_true: Sequence[int],
    y_probs: Sequence[Sequence[float]],
    target_names: Sequence[str] | None = None,
    output_dir: str | Path = "outputs/visualizations",
) -> dict[str, Path]:
    """Plot publication-quality multi-class ROC and Precision-Recall curves."""
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    out_files: dict[str, Path] = {}

    missing_deps = []
    if not _MATPLOTLIB_AVAILABLE:
        missing_deps.append("matplotlib")
    if not _SKLEARN_AVAILABLE:
        missing_deps.append("scikit-learn")
    if not _NUMPY_AVAILABLE:
        missing_deps.append("numpy")

    if missing_deps:
        LOGGER.warning("Missing required libraries (%s) for ROC/PR curves. Run: pip install %s", ", ".join(missing_deps), " ".join(missing_deps))
        return out_files
    if len(y_true) == 0:
        LOGGER.warning("y_true data sequence is empty; ROC/PR curves skipped.")
        return out_files

    y_t = np.array(y_true)
    y_p = np.array(y_probs)
    if y_p.ndim != 2 or len(y_t) != len(y_p) or y_p.shape[1] < 2:
        raise ValueError("ROC/PR data must contain one row of class probabilities per sample.")
    num_classes = y_p.shape[1]

    if target_names is None:
        names = [f"Class {i}" for i in range(num_classes)]
    else:
        names = list(target_names)

    # Binarize labels for multi-class ROC/PR
    y_t_bin = label_binarize(y_t, classes=list(range(num_classes)))
    if num_classes == 2 and y_t_bin.shape[1] == 1:
        y_t_bin = np.hstack((1 - y_t_bin, y_t_bin))

    # ROC Curves Plot
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6), dpi=300)
    for i in range(num_classes):
        if i < y_t_bin.shape[1] and y_t_bin[:, i].any() and not y_t_bin[:, i].all():
            fpr, tpr, _ = roc_curve(y_t_bin[:, i], y_p[:, i])
            roc_auc = auc(fpr, tpr)
            label_text = f"{names[i]} (AUC = {roc_auc:.3f})" if i < len(names) else f"Class {i} (AUC = {roc_auc:.3f})"
            ax_roc.plot(fpr, tpr, lw=2, label=label_text)

    ax_roc.plot([0, 1], [0, 1], 'k--', lw=1.5, label='Random Chance')
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.05])
    ax_roc.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    ax_roc.set_ylabel('True Positive Rate (Sensitivity)', fontsize=11)
    ax_roc.set_title('Receiver Operating Characteristic (ROC) Curves', fontsize=13, fontweight='bold')
    ax_roc.legend(loc='lower right', fontsize=9)
    ax_roc.grid(True, linestyle='--', alpha=0.5)

    roc_png = target_dir / "roc_curves.png"
    plt.savefig(roc_png, dpi=300, bbox_inches='tight')
    plt.close(fig_roc)
    out_files["roc_curves_png"] = roc_png

    # PR Curves Plot
    fig_pr, ax_pr = plt.subplots(figsize=(8, 6), dpi=300)
    for i in range(num_classes):
        if i < y_t_bin.shape[1] and y_t_bin[:, i].any() and not y_t_bin[:, i].all():
            precision, recall, _ = precision_recall_curve(y_t_bin[:, i], y_p[:, i])
            label_text = names[i] if i < len(names) else f"Class {i}"
            ax_pr.plot(recall, precision, lw=2, label=label_text)

    ax_pr.set_xlabel('Recall', fontsize=11)
    ax_pr.set_ylabel('Precision', fontsize=11)
    ax_pr.set_title('Precision-Recall Curves', fontsize=13, fontweight='bold')
    ax_pr.legend(loc='lower left', fontsize=9)
    ax_pr.grid(True, linestyle='--', alpha=0.5)

    pr_png = target_dir / "pr_curves.png"
    plt.savefig(pr_png, dpi=300, bbox_inches='tight')
    plt.close(fig_pr)
    out_files["pr_curves_png"] = pr_png

    LOGGER.info("Saved ROC and PR curves to: %s", target_dir)
    return out_files


def export_publication_figures(
    metrics: Any,
    history: list[dict[str, Any]] | None = None,
    output_dir: str | Path = "outputs/visualizations",
) -> dict[str, Path]:
    """Export complete publication figure bundle into output directory."""
    target_dir = Path(output_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    if history:
        generated.update(plot_training_history(history, target_dir))

    LOGGER.info("Exported publication figures bundle to: %s", target_dir)
    return generated
