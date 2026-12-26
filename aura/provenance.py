"""Model input/output contracts shared by training, evaluation and serving."""

from __future__ import annotations

import logging
from typing import Any

from aura.config import DatasetConfig

LOGGER = logging.getLogger(__name__)

# Historical checkpoints did not store the taxonomy. Never reinterpret their
# outputs according to a new order of class names in a local YAML file.
LEGACY_LABELS = (
    "Normal", "Violence", "Abuse", "Robbery", "Accident", "Explosion",
    "Burglary", "Fire", "Theft", "Shooting", "Arrest", "Vandalism",
)


def model_contract(model: Any) -> dict[str, Any] | None:
    """Get the actual output order and input shape, independent of YAML key order."""
    config = getattr(getattr(model, "model", None), "config", None)
    if config is None or not hasattr(config, "id2label"):
        return None
    labels = config.id2label
    return {
        "labels": [labels[i] for i in range(len(labels))],
        "clip_length": config.num_frames,
        "image_size": config.image_size,
    }


def validate_input(model: Any, config: DatasetConfig) -> None:
    actual = model_contract(model)
    expected = {
        "labels": sorted(config.labels, key=config.labels.get),
        "clip_length": config.clip_length,
        "image_size": config.image_size,
    }
    if actual is not None and actual != expected:
        raise ValueError("Model label order or input dimensions do not match dataset configuration.")


def validate_checkpoint(model: Any, saved: dict[str, Any] | None) -> None:
    actual = model_contract(model)
    if saved is None and actual is not None:
        LOGGER.warning("Legacy checkpoint: assuming the original 12-label, 16×224 AURA input contract.")
        saved = {"labels": list(LEGACY_LABELS), "clip_length": 16, "image_size": 224}
    if saved != actual:
        raise ValueError("Checkpoint label order or input dimensions disagree with the model.")
