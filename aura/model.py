"""PyTorch VideoMAE model wrapper for video aggression classification."""

from __future__ import annotations

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)

_TORCH_IMPORT_ERROR: Exception | None = None
_TRANSFORMERS_IMPORT_ERROR: Exception | None = None

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError as err:  # pragma: no cover
    _TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = err
    class nn:  # type: ignore[no-redef]
        Module = object

try:
    from transformers import VideoMAEForVideoClassification
    _TRANSFORMERS_AVAILABLE = True
except ImportError as err:  # pragma: no cover
    _TRANSFORMERS_AVAILABLE = False
    _TRANSFORMERS_IMPORT_ERROR = err
    VideoMAEForVideoClassification = Any  # type: ignore[assignment, misc]


class ModelError(RuntimeError):
    """Raised when model construction or forward pass fails."""


class AURAVideoMAEClassifier(nn.Module):
    """Transfer learning video classification model based on Hugging Face VideoMAE."""

    def __init__(
        self,
        num_classes: int = 12,
        id2label: dict[int, str] | None = None,
        label2id: dict[str, int] | None = None,
        pretrained_model_name_or_path: str = "MCG-NJU/videomae-base",
        freeze_backbone: bool = True,
        dropout_rate: float = 0.1,
        class_weights: Any | None = None,
        loss_type: str = "weighted_ce",
        label_smoothing: float = 0.05,
        focal_gamma: float = 2.0,
    ) -> None:
        """Initialize the VideoMAE classifier."""
        super().__init__()

        if not _TORCH_AVAILABLE:
            raise ModelError(
                f"PyTorch ('torch') is not installed in the active Python environment: {_TORCH_IMPORT_ERROR}"
            )
        if not _TRANSFORMERS_AVAILABLE:
            raise ModelError(
                "Hugging Face 'transformers' is not installed in the active Python environment. "
                f"Please run 'pip install transformers'. Error: {_TRANSFORMERS_IMPORT_ERROR}"
            )

        if id2label is None:
            id2label = {i: f"CLASS_{i}" for i in range(num_classes)}
        if label2id is None:
            label2id = {label: idx for idx, label in id2label.items()}

        self.num_classes = num_classes
        self.freeze_backbone_flag = freeze_backbone
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

        if _TORCH_AVAILABLE and class_weights is not None:
            weights_tensor = (
                class_weights
                if isinstance(class_weights, torch.Tensor)
                else torch.tensor(class_weights, dtype=torch.float32)
            )
            self.register_buffer("class_weights_tensor", weights_tensor)
        elif _TORCH_AVAILABLE:
            self.register_buffer("class_weights_tensor", None)
        else:
            self.class_weights_tensor = None

        try:
            self.model = VideoMAEForVideoClassification.from_pretrained(
                pretrained_model_name_or_path,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
            )
        except Exception as error:
            raise ModelError(
                f"Failed to load VideoMAE model {pretrained_model_name_or_path!r}: {error}"
            ) from error

        # Set classifier dropout if supported
        if hasattr(self.model, "classifier") and hasattr(self.model.classifier, "dropout"):
            if isinstance(self.model.classifier, nn.Sequential):
                for module in self.model.classifier:
                    if isinstance(module, nn.Dropout):
                        module.p = dropout_rate

        if freeze_backbone:
            self.freeze_backbone()
        else:
            self.unfreeze_backbone()

    def freeze_backbone(self) -> None:
        """Freeze parameters of the VideoMAE backbone encoder, keeping classifier head trainable."""
        if self.model is None or not hasattr(self.model, "videomae"):
            return
        for param in self.model.videomae.parameters():
            param.requires_grad = False

        if hasattr(self.model, "classifier"):
            for param in self.model.classifier.parameters():
                param.requires_grad = True

        self.freeze_backbone_flag = True
        trainable, total = self.get_trainable_parameters_count()
        LOGGER.info("VideoMAE backbone frozen. Trainable parameters: %d / %d", trainable, total)

    def unfreeze_backbone(self) -> None:
        """Unfreeze all VideoMAE parameters for full end-to-end fine-tuning."""
        if self.model is None:
            return
        for param in self.model.parameters():
            param.requires_grad = True
        self.freeze_backbone_flag = False
        trainable, total = self.get_trainable_parameters_count()
        LOGGER.info("VideoMAE backbone unfrozen. Trainable parameters: %d / %d", trainable, total)

    def unfreeze_last_n_layers(self, n: int) -> None:
        """Unfreeze the classification head and the last `n` layers of the encoder."""
        if self.model is None or not hasattr(self.model, "videomae"):
            return
        self.freeze_backbone()
        if hasattr(self.model, "classifier"):
            for param in self.model.classifier.parameters():
                param.requires_grad = True

        encoder_layers = self.model.videomae.encoder.layer
        num_layers = len(encoder_layers)
        for layer in encoder_layers[max(0, num_layers - n):]:
            for param in layer.parameters():
                param.requires_grad = True
        self.freeze_backbone_flag = False
        trainable, total = self.get_trainable_parameters_count()
        LOGGER.info("Unfrozen last %d encoder layers. Trainable parameters: %d / %d", n, trainable, total)

    def get_trainable_parameters_count(self) -> tuple[int, int]:
        """Return (trainable_parameters_count, total_parameters_count)."""
        if self.model is None:
            return (0, 0)
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return (trainable, total)

    def compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Compute class-balanced or focal loss to prevent class collapse on rare categories."""
        if not _TORCH_AVAILABLE:
            raise ModelError("PyTorch is required for loss computation.")

        weights = getattr(self, "class_weights_tensor", None)
        if weights is not None and weights.device != logits.device:
            weights = weights.to(logits.device)

        if self.loss_type == "focal":
            ce = torch.nn.functional.cross_entropy(
                logits,
                labels,
                weight=weights,
                reduction="none",
                label_smoothing=self.label_smoothing,
            )
            pt = torch.exp(-ce)
            focal = ((1.0 - pt) ** self.focal_gamma) * ce
            return focal.mean()
        elif self.loss_type == "weighted_ce" and weights is not None:
            return torch.nn.functional.cross_entropy(
                logits,
                labels,
                weight=weights,
                label_smoothing=self.label_smoothing,
            )
        else:
            return torch.nn.functional.cross_entropy(
                logits,
                labels,
                label_smoothing=self.label_smoothing,
            )

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass through VideoMAE with optional class-balanced loss."""
        if self.model is None:
            raise ModelError("Model was initialized without PyTorch/Transformers dependencies.")

        outputs = self.model(pixel_values=pixel_values, labels=None)
        logits = outputs.logits

        loss = None
        if labels is not None:
            loss = self.compute_loss(logits, labels)

        return {
            "logits": logits,
            "loss": loss,
            "outputs": outputs,
        }
