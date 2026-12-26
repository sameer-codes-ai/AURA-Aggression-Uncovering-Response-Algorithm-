"""PyTorch Dataset and DataLoader integration for preprocessed VideoMAE clips."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, Callable, Sequence

from aura.config import ConfigurationError, DatasetConfig
from aura.splits import MANIFEST_NAME, read_split

LOGGER = logging.getLogger(__name__)

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

try:
    import numpy as np
    IMAGENET_MEAN: np.ndarray | None = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD: np.ndarray | None = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    _NUMPY_AVAILABLE = True
except ImportError:  # pragma: no cover - optional at runtime until dependencies are installed.
    _NUMPY_AVAILABLE = False
    IMAGENET_MEAN = None
    IMAGENET_STD = None

try:
    from PIL import Image
    _PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - optional at runtime until dependencies are installed.
    _PIL_AVAILABLE = False
    Image = Any  # type: ignore[assignment, misc]

try:
    import torch
    from torch.utils.data import DataLoader, Dataset

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional at runtime until dependencies are installed.
    _TORCH_AVAILABLE = False

    class Dataset:  # type: ignore[no-redef]
        """Fallback base class when PyTorch is not installed."""

        pass

    DataLoader = Any  # type: ignore[assignment, misc]


class DatasetLoadError(RuntimeError):
    """Raised when a preprocessed clip cannot be loaded or parsed."""


@dataclass(frozen=True, slots=True)
class ClipSample:
    """Metadata describing a single preprocessed clip directory."""

    clip_id: str
    clip_dir: Path
    label_name: str
    label_id: int
    frame_paths: tuple[Path, ...]


class AURAVideoDataset(Dataset):
    """PyTorch Dataset loading 16-frame preprocessed video clips for VideoMAE."""

    def __init__(
        self,
        processed_dir: str | Path,
        split: str | None = "train",
        *,
        labels: dict[str, int] | None = None,
        transform: Callable[[list[Image.Image]], Any] | None = None,
        image_processor: Any | None = None,
        config: DatasetConfig | None = None,
        manifest_path: str | Path | None = None,
    ) -> None:
        """Initialize dataset from preprocessed clip storage.

        Args:
            processed_dir: Path to processed root directory or split directory.
            split: Named split to load, or None for a standalone clip directory.
            labels: Optional label-to-id mapping. If None, derived from config or clips.
            transform: Optional callable taking a list of PIL Images and returning transformed data.
            image_processor: Optional Hugging Face VideoMAEImageProcessor instance.
            config: Optional DatasetConfig for unified label resolution.
            manifest_path: Optional separate manifest referencing clips under processed_dir.
        """
        super().__init__()
        root = Path(processed_dir).resolve()
        if split is not None and (not split or Path(split).name != split or split in {".", ".."}):
            raise DatasetLoadError(f"Invalid split name: {split!r}")
        if manifest_path is not None and split is None:
            raise DatasetLoadError("A manifest requires a named split.")
        manifest = split is not None and (manifest_path is not None or (root / MANIFEST_NAME).is_file())
        metadata_paths = None
        if manifest:
            try:
                metadata_paths = read_split(
                    root, split, Path(manifest_path) if manifest_path is not None else None, config=config
                )
            except (OSError, ValueError) as error:
                raise DatasetLoadError(str(error)) from error
        split_dir = root if manifest or split is None or root.name == split else root / split

        if not split_dir.is_dir():
            raise DatasetLoadError(f"Processed directory split does not exist: {split_dir}")

        self.split_dir = split_dir
        self.split = split
        self.transform = transform
        self.image_processor = image_processor

        # Resolve label mapping
        if labels is not None:
            self.label_to_id = dict(labels)
        elif config is not None:
            self.label_to_id = dict(config.labels)
        else:
            self.label_to_id = self._discover_labels(split_dir, metadata_paths)

        if (any(type(i) is not int for i in self.label_to_id.values())
                or set(self.label_to_id.values()) != set(range(len(self.label_to_id)))):
            raise DatasetLoadError("Label IDs must be unique contiguous integers starting at zero.")
        if config is not None and self.label_to_id != config.labels:
            raise DatasetLoadError("Explicit labels disagree with the dataset configuration.")
        self._validate_stored_ids = config is not None
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}

        # Discover all clip samples
        self.samples = tuple(self._find_clips(split_dir, metadata_paths))
        if metadata_paths is not None and len(self.samples) != len(metadata_paths):
            raise DatasetLoadError(f"Split {split!r} contains missing or invalid clips in {root}.")
        if not self.samples:
            LOGGER.warning("No preprocessed clips found in: %s", split_dir)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0 or index >= len(self.samples):
            raise IndexError(f"Index {index} out of range for dataset with length {len(self.samples)}")

        sample = self.samples[index]
        images = self._load_frames(sample.frame_paths)

        if self.image_processor is not None:
            pixel_values = self._process_with_hf_processor(images)
        elif self.transform is not None:
            pixel_values = self.transform(images)
        else:
            pixel_values = self._default_tensor_transform(images)

        return {
            "pixel_values": pixel_values,
            "label": sample.label_id,
            "label_name": sample.label_name,
            "clip_id": sample.clip_id,
            "clip_path": str(sample.clip_dir),
        }

    @property
    def num_classes(self) -> int:
        return len(self.label_to_id)

    @property
    def class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {label: 0 for label in self.label_to_id}
        for sample in self.samples:
            if sample.label_name in counts:
                counts[sample.label_name] += 1
        return counts

    def compute_class_weights(
        self,
        method: str = "balanced",
        smoothing: float = 0.1,
    ) -> list[float]:
        """Compute per-class weights for loss re-balancing across imbalanced classes.

        Args:
            method: 'balanced' for inverse frequency (N / (C * Nc)),
                    'sqrt' for smoothed inverse square root frequency (sqrt(N / Nc)).
            smoothing: Smoothing parameter in [0, 1] to temper extreme weight spikes.

        Returns:
            List of float weights aligned with label IDs [0..num_classes-1].
        """
        counts = self.class_counts
        total_samples = len(self.samples)
        num_classes = self.num_classes
        if total_samples == 0 or num_classes == 0:
            return [1.0] * num_classes

        weights: list[float] = []
        for idx in range(num_classes):
            label_name = self.id_to_label.get(idx, "")
            count = counts.get(label_name, 0)
            if count == 0:
                weights.append(1.0)
                continue

            if method == "sqrt":
                raw_w = (total_samples / max(1, count)) ** 0.5
            else:  # 'balanced'
                raw_w = total_samples / (num_classes * max(1, count))

            smoothed_w = (1.0 - smoothing) * raw_w + smoothing * 1.0
            weights.append(float(smoothed_w))

        # Normalize weights so their mean is 1.0
        mean_w = sum(weights) / len(weights)
        if mean_w > 0:
            weights = [w / mean_w for w in weights]
        return weights

    def compute_sample_weights(self) -> list[float]:
        """Compute sampling weight for each sample for WeightedRandomSampler."""
        counts = self.class_counts
        weights: list[float] = []
        for sample in self.samples:
            count = counts.get(sample.label_name, 1)
            weights.append(1.0 / max(1, count))
        return weights

    def _discover_labels(self, root: Path, metadata_paths: Sequence[Path] | None) -> dict[str, int]:
        labels: set[str] = set()
        for metadata_file in metadata_paths if metadata_paths is not None else root.rglob("metadata.json"):
            try:
                data = json.loads(metadata_file.read_text(encoding="utf-8"))
                if "label" in data and isinstance(data["label"], str):
                    labels.add(data["label"])
            except (json.JSONDecodeError, OSError):
                continue
        if not labels:
            # Fall back to folder names under root
            labels = {
                item.name
                for item in root.iterdir()
                if item.is_dir() and not item.name.startswith(".")
            }
        return {label: idx for idx, label in enumerate(sorted(labels))}

    def _find_clips(self, root: Path, metadata_paths: Sequence[Path] | None) -> list[ClipSample]:
        clips: list[ClipSample] = []
        for metadata_file in metadata_paths if metadata_paths is not None else sorted(root.rglob("metadata.json")):
            clip_dir = metadata_file.parent
            if clip_dir.name.startswith("."):
                continue
            try:
                data = json.loads(metadata_file.read_text(encoding="utf-8"))
                label_name = data.get("label")
                if not label_name or not isinstance(label_name, str):
                    continue
                if label_name not in self.label_to_id:
                    raise DatasetLoadError(f"Unknown label {label_name!r} in {metadata_file}")
                label_id = self.label_to_id[label_name]
                if self._validate_stored_ids and "label_id" in data and (
                    type(data["label_id"]) is not int or data["label_id"] != label_id
                ):
                    raise DatasetLoadError(f"Stored label ID disagrees with config in {metadata_file}")
            except (json.JSONDecodeError, OSError):
                continue

            frames = tuple(
                sorted(
                    [
                        path
                        for path in clip_dir.iterdir()
                        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
                    ]
                )
            )
            if not frames:
                LOGGER.warning("Clip directory has no image frames: %s", clip_dir)
                continue

            clips.append(
                ClipSample(
                    clip_id=clip_dir.name,
                    clip_dir=clip_dir,
                    label_name=label_name,
                    label_id=label_id,
                    frame_paths=frames,
                )
            )
        return clips

    def _load_frames(self, frame_paths: Sequence[Path]) -> list[Image.Image]:
        images: list[Image.Image] = []
        for path in frame_paths:
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            except Exception as error:
                raise DatasetLoadError(f"Failed to load frame {path}: {error}") from error
        return images

    def _process_with_hf_processor(self, images: list[Image.Image]) -> Any:
        """Process PIL images using Hugging Face VideoMAEImageProcessor or AutoImageProcessor."""
        encoded = self.image_processor(images, return_tensors="pt")
        pixel_values = encoded.get("pixel_values")
        if pixel_values is None:
            raise DatasetLoadError("Hugging Face image processor did not return 'pixel_values'.")
        if _TORCH_AVAILABLE and isinstance(pixel_values, torch.Tensor) and pixel_values.ndim == 5:
            pixel_values = pixel_values.squeeze(0)
        return pixel_values

    def _default_tensor_transform(self, images: list[Image.Image]) -> Any:
        """Convert list of PIL images to ImageNet-normalized PyTorch float tensor (T, C, H, W)."""
        if not _NUMPY_AVAILABLE:
            raise DatasetLoadError("numpy is required for default tensor transformation.")
        frames = [np.array(img, dtype=np.float32) / 255.0 for img in images]
        stacked = np.stack(frames, axis=0)  # Shape: (T, H, W, C)

        normalized = (stacked - IMAGENET_MEAN) / IMAGENET_STD  # (T, H, W, C)
        transposed = np.transpose(normalized, (0, 3, 1, 2))  # (T, C, H, W)

        if _TORCH_AVAILABLE:
            return torch.from_numpy(transposed).float()
        return transposed


def collate_video_clips(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate dataset samples into a batched dictionary for VideoMAE models."""
    if not batch:
        return {}

    clip_ids = [item["clip_id"] for item in batch]
    clip_paths = [item["clip_path"] for item in batch]
    label_names = [item["label_name"] for item in batch]

    if _TORCH_AVAILABLE:
        pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    elif _NUMPY_AVAILABLE:
        pixel_values = np.stack([item["pixel_values"] for item in batch], axis=0)
        labels = np.array([item["label"] for item in batch], dtype=np.int64)
    else:
        pixel_values = [item["pixel_values"] for item in batch]
        labels = [item["label"] for item in batch]

    return {
        "pixel_values": pixel_values,
        "labels": labels,
        "label_names": label_names,
        "clip_ids": clip_ids,
        "clip_paths": clip_paths,
    }


def create_dataloader(
    dataset: AURAVideoDataset,
    batch_size: int = 4,
    shuffle: bool = False,
    balanced_sampling: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    collate_fn: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> DataLoader:
    """Construct a PyTorch DataLoader for an AURAVideoDataset instance.

    Args:
        dataset: AURAVideoDataset instance.
        batch_size: Number of samples per batch.
        shuffle: Whether to shuffle data (ignored if balanced_sampling is True).
        balanced_sampling: If True, uses WeightedRandomSampler to uniformly sample minority classes.
        num_workers: Number of worker subprocesses.
        pin_memory: Pin memory for GPU transfer.
        drop_last: Drop the last incomplete batch.
        collate_fn: Function to merge samples into batches.
    """
    if not _TORCH_AVAILABLE:
        raise RuntimeError("PyTorch (torch) must be installed to create a DataLoader.")

    if collate_fn is None:
        collate_fn = collate_video_clips

    sampler = None
    if balanced_sampling and len(dataset) > 0:
        from torch.utils.data import WeightedRandomSampler

        sample_weights = dataset.compute_sample_weights()
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
    )
