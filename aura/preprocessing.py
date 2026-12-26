"""Uniform clip sampling and image preprocessing for AURA datasets."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha1
import json
import logging
from pathlib import Path
import shutil
from typing import Iterable
from uuid import uuid4

import numpy as np
from PIL import Image, UnidentifiedImageError

from aura.config import DatasetConfig
from aura.dataset_sources import VideoSample
from aura.state import ProcessingStatus

LOGGER = logging.getLogger(__name__)

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False


class PreprocessingError(RuntimeError):
    """Raised when a source sample cannot be converted into a clip."""


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """The outcome of attempting to write one processed clip."""

    sample_id: str
    output_path: Path
    status: ProcessingStatus | str
    message: str = ""


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    """Aggregate results for a preprocessing invocation."""

    written: int
    skipped: int
    failed: int
    results: tuple[ProcessResult, ...]


def uniform_indices(frame_count: int, clip_length: int) -> tuple[int, ...]:
    """Select exactly ``clip_length`` ordered, uniformly spaced frame positions."""
    if frame_count < 1:
        raise PreprocessingError("Cannot sample a clip from zero frames.")
    if clip_length < 1:
        raise PreprocessingError("clip_length must be positive.")
    return tuple(np.linspace(0, frame_count - 1, num=clip_length, dtype=np.int64).tolist())


def process_samples(
    config: DatasetConfig,
    samples: Iterable[VideoSample],
    *,
    workers: int = 1,
    overwrite: bool = False,
    dry_run: bool = False,
) -> ProcessingSummary:
    """Resize and write samples, isolating recoverable per-sample failures."""
    items = list(samples)
    destinations: set[Path] = set()
    for item in items:
        path = output_clip_path(config, item)
        if path in destinations:
            raise PreprocessingError(f"Multiple input videos resolve to the same clip: {path}")
        destinations.add(path)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if dry_run:
        results = tuple(
            ProcessResult(sample.identifier, output_clip_path(config, sample), ProcessingStatus.PLANNED)
            for sample in items
        )
        return ProcessingSummary(0, 0, 0, results)

    results: list[ProcessResult] = []
    if workers == 1:
        iterator = tqdm(items, desc="Processing Clips", unit="clip") if _TQDM_AVAILABLE else items
        for sample in iterator:
            results.append(_process_one(config, sample, overwrite=overwrite))
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="aura-preprocess") as pool:
            futures = {
                pool.submit(_process_one, config, sample, overwrite=overwrite): sample for sample in items
            }
            futures_iter = (
                tqdm(as_completed(futures), total=len(futures), desc=f"Processing Clips ({workers} workers)", unit="clip")
                if _TQDM_AVAILABLE
                else as_completed(futures)
            )
            for future in futures_iter:
                sample = futures[future]
                try:
                    results.append(future.result())
                except Exception as error:  # Defensive boundary for worker faults.
                    LOGGER.exception("Unexpected worker failure for %s", sample.identifier)
                    results.append(
                        ProcessResult(sample.identifier, output_clip_path(config, sample), ProcessingStatus.FAILED, str(error))
                    )
    results.sort(key=lambda item: item.sample_id)
    return ProcessingSummary(
        written=sum(item.status == ProcessingStatus.WRITTEN for item in results),
        skipped=sum(item.status == ProcessingStatus.SKIPPED for item in results),
        failed=sum(item.status == ProcessingStatus.FAILED for item in results),
        results=tuple(results),
    )


def output_clip_path(config: DatasetConfig, sample: VideoSample) -> Path:
    """Return a deterministic and collision-resistant processed clip directory."""
    digest = sha1(sample.identifier.encode("utf-8"), usedforsecurity=False).hexdigest()[:12]
    return config.processed_dir / sample.split / sample.label / f"clip_{digest}"


def _process_one(config: DatasetConfig, sample: VideoSample, *, overwrite: bool) -> ProcessResult:
    target = output_clip_path(config, sample)
    if target.exists() and not overwrite:
        return ProcessResult(sample.identifier, target, ProcessingStatus.SKIPPED, "Output already exists")

    temporary = target.with_name(f".{target.name}.{uuid4().hex}.partial")
    try:
        selected = _load_selected_frames(sample, config.clip_length)
        temporary.mkdir(parents=True, exist_ok=False)
        for position, image in enumerate(selected, start=1):
            resized = image.resize((config.image_size, config.image_size), Image.Resampling.BILINEAR)
            resized.save(temporary / f"{position:06d}.jpg", format="JPEG", quality=95)
        metadata = {
            "source": sample.source_name,
            "source_video_id": sample.video_id,
            "label": sample.label,
            "label_id": config.labels[sample.label],
            "clip_length": config.clip_length,
            "image_size": config.image_size,
            "sampling": "uniform",
            "media_type": sample.media_type,
        }
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary.replace(target)
        return ProcessResult(sample.identifier, target, ProcessingStatus.WRITTEN)
    except (OSError, UnidentifiedImageError, PreprocessingError) as error:
        LOGGER.warning("Failed to process %s: %s", sample.identifier, error)
        return ProcessResult(sample.identifier, target, ProcessingStatus.FAILED, str(error))
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)


def _load_selected_frames(sample: VideoSample, clip_length: int) -> list[Image.Image]:
    if sample.media_type == "frames":
        indices = uniform_indices(len(sample.frame_paths), clip_length)
        images: list[Image.Image] = []
        for index in indices:
            with Image.open(sample.frame_paths[index]) as image:
                images.append(image.convert("RGB"))
        return images
    if sample.media_type == "video":
        return read_video_frames(sample.path, clip_length)
    raise PreprocessingError(f"Unknown media type: {sample.media_type}")


def read_video_frames(video_path: Path, clip_length: int) -> list[Image.Image]:
    """Decode uniformly positioned video frames using OpenCV only when required."""
    try:
        import cv2
    except ImportError as error:  # pragma: no cover - dependency is declared.
        raise PreprocessingError("opencv-python is required to preprocess video files.") from error

    capture = cv2.VideoCapture(str(video_path))
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 1:
            raise PreprocessingError(f"Video has no readable frames: {video_path}")
        images: list[Image.Image] = []
        for index in uniform_indices(frame_count, clip_length):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise PreprocessingError(f"Could not decode frame {index} from {video_path}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            images.append(Image.fromarray(rgb))
        return images
    finally:
        capture.release()
