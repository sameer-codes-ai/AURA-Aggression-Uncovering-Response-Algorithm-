"""PyTorch VideoMAE model wrapper for video aggression classification."""

from __future__ import annotations

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional until dependencies installed.
    _TORCH_AVAILABLE = False
    class nn:  # type: ignore[no-redef]
        Module = object

try:
    from transformers import VideoMAEForVideoClassification
    _TRANSFORMERS_AVAILABLE = True
except ImportError:  # pragma: no cover - optional until dependencies installed.
    _TRANSFORMERS_AVAILABLE = False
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
    ) -> None:
        """Initialize the VideoMAE classifier.

        Args:
            num_classes: Number of target output classes.
            id2label: Optional mapping from integer ID to string label.
            label2id: Optional mapping from string label to integer ID.
            pretrained_model_name_or_path: Hugging Face model checkpoint path or name.
            freeze_backbone: If True, freezes VideoMAE encoder parameters initially.
            dropout_rate: Dropout rate for classification head.
        """
        super().__init__()
        if not _TORCH_AVAILABLE or not _TRANSFORMERS_AVAILABLE:
            LOGGER.warning("PyTorch or Transformers not installed; model placeholder initialized.")
            self.model = None
            self.num_classes = num_classes
            self.freeze_backbone_flag = freeze_backbone
            return

        if id2label is None:
            id2label = {i: f"CLASS_{i}" for i in range(num_classes)}
        if label2id is None:
            label2id = {label: idx for idx, label in id2label.items()}

        self.num_classes = num_classes
        self.freeze_backbone_flag = freeze_backbone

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
        """Freeze parameters of the VideoMAE backbone encoder."""
        if self.model is None or not hasattr(self.model, "videomae"):
            return
        for param in self.model.videomae.parameters():
            param.requires_grad = False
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
        # Unfreeze classifier head
        if hasattr(self.model, "classifier"):
            for param in self.model.classifier.parameters():
                param.requires_grad = True

        # Unfreeze last n encoder layers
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

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Forward pass through VideoMAE.

        Args:
            pixel_values: Tensor of shape (batch_size, clip_length, channels, height, width).
            labels: Optional Tensor of ground-truth target labels.

        Returns:
            Dictionary containing 'logits', 'loss' (if labels provided), and 'loss_dict'.
        """
        if self.model is None:
            raise ModelError("Model was initialized without PyTorch/Transformers dependencies.")

        outputs = self.model(pixel_values=pixel_values, labels=labels)
        return {
            "logits": outputs.logits,
            "loss": outputs.loss,
            "outputs": outputs,
        }
