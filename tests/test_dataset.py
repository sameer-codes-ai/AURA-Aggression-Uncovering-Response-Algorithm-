from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import pytest

from aura.config import DatasetConfig
from aura.dataset import AURAVideoDataset, DatasetLoadError, collate_video_clips, create_dataloader

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 10), color).save(path)


def _create_synthetic_processed_dataset(root: Path) -> Path:
    processed_dir = root / "processed"
    train_dir = processed_dir / "train"

    # Clip 1: Normal
    clip1_dir = train_dir / "Normal" / "clip_001"
    clip1_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 5):
        _write_image(clip1_dir / f"{idx:06d}.jpg", (idx * 20, 0, 0))
    metadata1 = {
        "clip_length": 4,
        "image_size": 10,
        "label": "Normal",
        "label_id": 0,
        "media_type": "frames",
        "sampling": "uniform",
        "source": "synthetic",
        "source_video_id": "vid1",
    }
    (clip1_dir / "metadata.json").write_text(json.dumps(metadata1), encoding="utf-8")

    # Clip 2: Violence
    clip2_dir = train_dir / "Violence" / "clip_002"
    clip2_dir.mkdir(parents=True, exist_ok=True)
    for idx in range(1, 5):
        _write_image(clip2_dir / f"{idx:06d}.jpg", (0, idx * 20, 0))
    metadata2 = {
        "clip_length": 4,
        "image_size": 10,
        "label": "Violence",
        "label_id": 1,
        "media_type": "frames",
        "sampling": "uniform",
        "source": "synthetic",
        "source_video_id": "vid2",
    }
    (clip2_dir / "metadata.json").write_text(json.dumps(metadata2), encoding="utf-8")

    return processed_dir


def test_dataset_discovery_and_indexing(tmp_path: Path) -> None:
    processed_dir = _create_synthetic_processed_dataset(tmp_path)
    labels = {"Normal": 0, "Violence": 1}

    dataset = AURAVideoDataset(processed_dir, split="train", labels=labels)

    assert len(dataset) == 2
    assert dataset.num_classes == 2
    assert dataset.class_counts == {"Normal": 1, "Violence": 1}

    sample0 = dataset[0]
    assert sample0["label_name"] in labels
    assert "pixel_values" in sample0
    assert "clip_id" in sample0
    assert "clip_path" in sample0

    # Shape should be (T=4, C=3, H=10, W=10)
    shape = tuple(sample0["pixel_values"].shape)
    assert shape == (4, 3, 10, 10)


def test_label_ids_follow_the_active_mapping(tmp_path: Path) -> None:
    root = _create_synthetic_processed_dataset(tmp_path)
    subset = root / "train" / "Violence" / "clip_002"
    for labels in (None, {"Violence": 0}):
        dataset = AURAVideoDataset(subset, split=None, labels=labels)
        assert dataset.num_classes == 1 and dataset[0]["label"] == 0
    with pytest.raises(DatasetLoadError, match="Unknown label"):
        AURAVideoDataset(root, labels={"Normal": 0})
    with pytest.raises(DatasetLoadError, match="contiguous"):
        AURAVideoDataset(root, labels={"Normal": 0, "Violence": 2})

    yaml = tmp_path / "configs" / "dataset.yaml"
    yaml.parent.mkdir()
    yaml.write_text("labels: {Normal: 1, Violence: 0}", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="disagrees"):
        AURAVideoDataset(root, config=DatasetConfig.load(yaml))


def test_custom_transform(tmp_path: Path) -> None:
    processed_dir = _create_synthetic_processed_dataset(tmp_path)

    def dummy_transform(images: list[Image.Image]) -> int:
        return len(images)

    dataset = AURAVideoDataset(processed_dir, split="train", transform=dummy_transform)
    sample = dataset[0]
    assert sample["pixel_values"] == 4


def test_mock_hf_image_processor(tmp_path: Path) -> None:
    processed_dir = _create_synthetic_processed_dataset(tmp_path)

    class MockHFProcessor:
        def __call__(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, Any]:
            arr = np.zeros((1, len(images), 3, 10, 10), dtype=np.float32)
            if HAS_TORCH:
                return {"pixel_values": torch.from_numpy(arr)}
            return {"pixel_values": arr}

    dataset = AURAVideoDataset(processed_dir, split="train", image_processor=MockHFProcessor())
    sample = dataset[0]
    shape = tuple(sample["pixel_values"].shape)
    assert shape == (4, 3, 10, 10)


def test_collate_video_clips(tmp_path: Path) -> None:
    processed_dir = _create_synthetic_processed_dataset(tmp_path)
    dataset = AURAVideoDataset(processed_dir, split="train")

    batch_list = [dataset[0], dataset[1]]
    collated = collate_video_clips(batch_list)

    assert "pixel_values" in collated
    assert "labels" in collated
    assert collated["clip_ids"] == ["clip_001", "clip_002"]

    pixel_shape = tuple(collated["pixel_values"].shape)
    assert pixel_shape == (2, 4, 3, 10, 10)


def test_dataloader_creation(tmp_path: Path) -> None:
    processed_dir = _create_synthetic_processed_dataset(tmp_path)
    dataset = AURAVideoDataset(processed_dir, split="train")

    if not HAS_TORCH:
        with pytest.raises(RuntimeError, match="PyTorch"):
            create_dataloader(dataset, batch_size=2)
    else:
        dataloader = create_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(dataloader))
        assert tuple(batch["pixel_values"].shape) == (2, 4, 3, 10, 10)
        assert tuple(batch["labels"].shape) == (2,)


def test_missing_split_directory_raises_error(tmp_path: Path) -> None:
    non_existent = tmp_path / "does_not_exist"
    with pytest.raises(DatasetLoadError, match="does not exist"):
        AURAVideoDataset(non_existent, split="val")

    existing_root = _create_synthetic_processed_dataset(tmp_path)
    with pytest.raises(DatasetLoadError, match="val"):
        AURAVideoDataset(existing_root, split="val")


def test_class_weights_and_balanced_sampling(tmp_path: Path) -> None:
    processed_dir = _create_synthetic_processed_dataset(tmp_path)
    dataset = AURAVideoDataset(processed_dir, split="train", labels={"Normal": 0, "Violence": 1})

    weights = dataset.compute_class_weights(method="balanced", smoothing=0.1)
    assert len(weights) == 2
    assert all(w > 0 for w in weights)

    sample_weights = dataset.compute_sample_weights()
    assert len(sample_weights) == len(dataset)

    if HAS_TORCH:
        dataloader = create_dataloader(dataset, batch_size=2, balanced_sampling=True)
        batch = next(iter(dataloader))
        assert tuple(batch["pixel_values"].shape) == (2, 4, 3, 10, 10)
