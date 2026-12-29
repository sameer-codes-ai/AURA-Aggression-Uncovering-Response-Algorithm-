"""Persistent pooled features for deterministic, frozen VideoMAE training."""

from __future__ import annotations

import logging
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aura.dataset import IMAGENET_MEAN, IMAGENET_STD, AURAVideoDataset
from aura.model import AURAVideoMAEClassifier

LOGGER = logging.getLogger(__name__)


def cache_directory(
    root: Path, model: AURAVideoMAEClassifier, fingerprint: str | None,
) -> Path:
    """Bind row order and frame contents to the verified split and actual restored encoder."""
    encoder = model.model.videomae
    if not model.freeze_backbone_flag or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Feature caching requires a fully frozen VideoMAE backbone.")
    if not fingerprint:
        raise ValueError("Feature caching requires a verified split manifest.")

    # Bump the format if decoding, normalization or pooling changes.
    digest = sha256(b"aura-rgb-pooled-v1")
    digest.update(fingerprint.encode())
    digest.update(IMAGENET_MEAN.tobytes())
    digest.update(IMAGENET_STD.tobytes())
    digest.update(encoder.config.to_json_string(use_diff=False).encode())
    for name, tensor in encoder.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy())
    directory = root / digest.hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _read_feature(path: Path, width: int) -> torch.Tensor | None:
    try:
        with np.load(path, allow_pickle=False) as entry:
            vector = entry[path.stem]
        if vector.shape == (width,) and vector.dtype == np.float32 and np.isfinite(vector).all():
            return torch.from_numpy(vector)
    except FileNotFoundError:
        return None
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError):
        pass
    LOGGER.warning("Rebuilding invalid cached feature %s", path)
    return None


def _write_feature(path: Path, vector: torch.Tensor) -> None:
    partial = path.with_name(f".{uuid4().hex}.partial")
    try:
        with partial.open("wb") as handle:
            np.savez(handle, **{path.stem: vector.numpy()})
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def cached_dataloader(
    loader: DataLoader, model: AURAVideoMAEClassifier, directory: Path, device: torch.device,
) -> DataLoader:
    """Extract once in manifest order, then sample lightweight rows from RAM each epoch."""
    dataset = loader.dataset
    if (not isinstance(dataset, AURAVideoDataset) or dataset.split not in {"train", "val"}
            or dataset.transform is not None or dataset.image_processor is not None):
        raise ValueError("Feature caching requires the default train or val clip transform.")

    width = model.model.config.hidden_size
    rows = []
    hits = 0
    model.eval()
    for index, sample in enumerate(tqdm(dataset.samples, desc=f"Cache {dataset.split}")):
        path = directory / f"{dataset.split}-{index}.npz"
        vector = _read_feature(path, width)
        if vector is None:
            # One clip at a time bounds extraction memory independently of head batch size.
            pixels = dataset[index]["pixel_values"].unsqueeze(0).contiguous().to(device)
            with torch.inference_mode():
                pooled = model.extract_features(pixels)
            # A first-token view can retain the entire sequence. Copy just this row
            # outside inference mode so the trainable head can save it for backward.
            vector = pooled[0].to(device="cpu", dtype=torch.float32, copy=True)
            del pixels, pooled
            if vector.shape != (width,) or not torch.isfinite(vector).all():
                raise ValueError(f"Invalid VideoMAE features for {sample.clip_dir}")
            _write_feature(path, vector)
        else:
            hits += 1
        rows.append({"features": vector, "labels": sample.label_id})

    LOGGER.info("%s features: %d reused, %d extracted", dataset.split, hits, len(rows) - hits)
    # Preserve shuffle, weighted replacement sampling and partial batches. Never
    # iterate the training sampler during extraction or consume its RNG state.
    return DataLoader(rows, batch_sampler=loader.batch_sampler, generator=loader.generator)
