"""PyTorch VideoMAE model wrapper for video aggression classification."""

from __future__ import annotations

from functools import partial
import logging
import math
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


# The original VideoMAE format stored Q/V biases beside the projections and
# had no K bias. Transformers 5.14.1 instead uses three biased Linear modules.
_ATTENTION_KEYS = {
    r"\.attention\.attention\.q_bias$": ".attention.attention.query.bias",
    r"\.attention\.attention\.v_bias$": ".attention.attention.value.bias",
}


def _validate_pretrained(model: Any, info: dict[str, Any]) -> None:
    """Allow a new classification head, never silently freeze a partial encoder."""
    params = dict(model.named_parameters())
    key_biases = {k for k in params if k.endswith(".attention.attention.key.bias")}
    missing = set(info["missing_keys"])
    # Only the full legacy layout is expected to omit all K biases. Never
    # overwrite any K bias actually supplied by a native checkpoint.
    if key_biases and key_biases <= missing:
        with torch.no_grad():
            for name in key_biases:
                params[name].zero_()
        missing -= key_biases
        LOGGER.info("Initialized %d implicit VideoMAE key biases to zero.", len(key_biases))

    mismatched = {name for name, _, _ in info["mismatched_keys"]}
    invalid = {
        key for key in missing | mismatched
        if not key.startswith(("classifier.", "fc_norm."))
    }
    invalid.update(
        key for key in info["unexpected_keys"]
        if key.startswith(("videomae.", "encoder.", "embeddings."))
    )
    if invalid or info["error_msgs"]:
        details = ", ".join(sorted(invalid) + list(info["error_msgs"]))
        raise ModelError(f"Incompatible VideoMAE backbone: {details}")


def _dropout_features(module: Any, inputs: tuple[Any, ...], *, rate: float) -> torch.Tensor:
    """Regularize classifier inputs without changing classifier.weight/bias keys."""
    return torch.nn.functional.dropout(inputs[0], p=rate, training=module.training)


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

        if not 0 <= dropout_rate <= 1:
            raise ModelError("dropout_rate must be between zero and one.")
        if not 0 <= label_smoothing <= 1:
            raise ModelError("label_smoothing must be between zero and one.")
        if not math.isfinite(focal_gamma) or focal_gamma < 0:
            raise ModelError("focal_gamma must be finite and nonnegative.")

        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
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
            self.model, loading_info = VideoMAEForVideoClassification.from_pretrained(
                pretrained_model_name_or_path,
                num_labels=num_classes,
                id2label=id2label,
                label2id=label2id,
                ignore_mismatched_sizes=True,
                key_mapping=_ATTENTION_KEYS,
                output_loading_info=True,
            )
        except Exception as error:
            raise ModelError(
                f"Failed to load VideoMAE model {pretrained_model_name_or_path!r}: {error}"
            ) from error

        _validate_pretrained(self.model, loading_info)
        if dropout_rate:
            self.model.classifier.register_forward_pre_hook(
                partial(_dropout_features, rate=dropout_rate)
            )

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

    def extract_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Pool VideoMAE tokens exactly as the classifier does, before trainable fc_norm."""
        if not self.freeze_backbone_flag or self.model.videomae.training:
            raise ModelError("Feature extraction requires a frozen encoder in evaluation mode.")
        tokens = self.model.videomae(pixel_values).last_hidden_state
        return tokens.mean(1) if self.model.fc_norm is not None else tokens[:, 0]

    def classify_features(self, features: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
        """Run the trainable head, including its existing classifier dropout hook."""
        if not self.freeze_backbone_flag:
            raise ModelError("Cached features cannot train an unfrozen encoder.")
        if self.model.fc_norm is not None:
            features = self.model.fc_norm(features)
        logits = self.model.classifier(features)
        return {"logits": logits, "loss": self.compute_loss(logits, labels)}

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
            # Weighting and label smoothing belong to the loss only; neither
            # should change the likelihood used by the focal modulation.
            pt = logits.softmax(dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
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
