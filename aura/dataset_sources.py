"""Raw dataset discovery and UCF-Crime frame organisation."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import re
import shutil
from typing import Iterable, Literal

from aura.config import ConfigurationError, DatasetConfig, SourceConfig

LOGGER = logging.getLogger(__name__)

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False
IMAGE_EXTENSIONS = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})
VIDEO_EXTENSIONS = frozenset({".avi", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg", ".webm"})
_FRAME_SUFFIX = re.compile(r"^(?P<video>.+)_(?P<index>\d+)$")
_NATURAL_PARTS = re.compile(r"(\d+)")


class DatasetLayoutError(RuntimeError):
    """Raised when a configured dataset is missing expected files or directories."""


@dataclass(frozen=True, slots=True)
class VideoSample:
    """One labelled video represented by images or a video file."""

    source_name: str
    split: str
    label: str
    video_id: str
    media_type: Literal["frames", "video"]
    path: Path
    frame_paths: tuple[Path, ...] = ()

    @property
    def identifier(self) -> str:
        """A stable identifier safe to use in metadata and output names."""
        return f"{self.source_name}:{self.video_id}"


@dataclass(frozen=True, slots=True)
class SourceInspection:
    """Summary returned by a non-mutating source inspection."""

    source_name: str
    source_type: str
    path: Path
    exists: bool
    videos: int
    frames: int
    labels: dict[str, int]


@dataclass(frozen=True, slots=True)
class OrganizeSummary:
    """Results from copying grouped UCF frames to their per-video layout."""

    videos_written: int
    videos_skipped: int
    frames_written: int
    output_dir: Path


def inspect_sources(config: DatasetConfig, names: list[str] | None = None) -> list[SourceInspection]:
    """Inspect configured sources without modifying the filesystem."""
    reports: list[SourceInspection] = []
    for source in config.selected_sources(names):
        if not source.path.exists():
            reports.append(
                SourceInspection(source.name, source.source_type, source.path, False, 0, 0, {})
            )
            continue
        samples = list(iter_source_samples(config, source))
        labels: dict[str, int] = defaultdict(int)
        for sample in samples:
            labels[sample.label] += 1
        reports.append(
            SourceInspection(
                source.name,
                source.source_type,
                source.path,
                True,
                len(samples),
                sum(len(sample.frame_paths) for sample in samples),
                dict(sorted(labels.items())),
            )
        )
    return reports


def iter_all_samples(config: DatasetConfig, names: list[str] | None = None) -> Iterable[VideoSample]:
    """Yield samples from all selected configured sources."""
    found = False
    for source in config.selected_sources(names):
        if names is None and not source.path.is_dir():
            LOGGER.warning("Skipping unavailable source %r at %s", source.name, source.path)
            continue
        found = True
        yield from iter_source_samples(config, source)
    if not found:
        raise DatasetLayoutError("None of the configured dataset roots are available.")


def iter_source_samples(config: DatasetConfig, source: SourceConfig) -> Iterable[VideoSample]:
    """Yield labelled samples for one recognised source layout."""
    if not source.path.exists():
        raise DatasetLayoutError(f"Source {source.name!r} does not exist: {source.path}")
    match source.source_type:
        case "folder_per_video":
            yield from _folder_per_video_samples(config, source)
        case "ucf_mixed_frames":
            yield from _ucf_samples(config, source)
        case "shanghaitech_frames":
            yield from _shanghaitech_samples(config, source)
        case "video_files":
            yield from _video_file_samples(config, source)
        case _:
            raise DatasetLayoutError(
                f"Source {source.name!r} has unsupported type {source.source_type!r}."
            )


def organize_ucf_frames(
    config: DatasetConfig,
    source_name: str = "ucf_crime",
    *,
    overwrite: bool = False,
) -> OrganizeSummary:
    """Copy mixed UCF frames into a separate, per-video directory structure."""
    source = config.selected_sources([source_name])[0]
    if source.source_type != "ucf_mixed_frames":
        raise DatasetLayoutError(f"Source {source_name!r} is not a ucf_mixed_frames source.")

    output_root = config.organized_ucf_dir / source.split
    groups = _ucf_frame_groups(source)
    written = skipped = frame_count = 0
    group_items = (
        tqdm(groups.items(), desc="Organizing UCF Video Frames", unit="video")
        if _TQDM_AVAILABLE
        else groups.items()
    )
    for (category, video_id), frames in group_items:
        target = output_root / category / video_id
        if target.exists() and not overwrite:
            skipped += 1
            continue
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=False)
        for frame in frames:
            shutil.copy2(frame, target / frame.name)
            frame_count += 1
        written += 1
    return OrganizeSummary(written, skipped, frame_count, output_root)


def _folder_per_video_samples(
    config: DatasetConfig, source: SourceConfig
) -> Iterable[VideoSample]:
    categories = source.categories or {
        directory.name: config.canonical_label(directory.name)
        for directory in source.path.iterdir()
        if directory.is_dir()
    }
    for raw_category, label in sorted(categories.items()):
        category_dir = source.path / raw_category
        if not category_dir.is_dir():
            LOGGER.warning("Configured category does not exist: %s", category_dir)
            continue
        for video_dir in sorted((item for item in category_dir.iterdir() if item.is_dir()), key=_path_key):
            frames = _frames_from_directory(video_dir)
            if frames:
                yield VideoSample(
                    source.name, source.split, label, f"{raw_category}/{video_dir.name}", "frames", video_dir, frames
                )


def _ucf_samples(config: DatasetConfig, source: SourceConfig) -> Iterable[VideoSample]:
    for (raw_category, video_id), frames in _ucf_frame_groups(source).items():
        yield VideoSample(
            source.name,
            source.split,
            config.canonical_label(raw_category),
            f"{raw_category}/{video_id}",
            "frames",
            frames[0].parent,
            frames,
        )


def read_video_labels(config: DatasetConfig, path: Path) -> dict[str, str]:
    """Parse the explicit ShanghaiTech ground truth for raw and prepared videos."""
    if not path.is_file():
        raise DatasetLayoutError(f"ShanghaiTech labels CSV not found: {path}")
    annotations: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"video_id", "label"}.issubset(reader.fieldnames or []):
            raise DatasetLayoutError("ShanghaiTech labels CSV requires video_id and label columns.")
        for row in reader:
            video_id = (row["video_id"] or "").strip()
            label = (row["label"] or "").strip()
            if not video_id or not label or video_id in annotations:
                raise DatasetLayoutError(f"Invalid or duplicate ShanghaiTech label on line {reader.line_num}.")
            annotations[video_id] = config.canonical_label(label)
    return annotations


def _shanghaitech_samples(config: DatasetConfig, source: SourceConfig) -> Iterable[VideoSample]:
    annotations: dict[str, str] = {}
    if source.labels_file is not None:
        annotations = read_video_labels(config, source.labels_file)
    elif not source.default_label:
        raise DatasetLayoutError(
            f"ShanghaiTech source {source.name!r} requires a labels_file."
        )
    for frames_dir in sorted(
        (item for item in source.path.rglob("frames") if item.is_dir()), key=_path_key
    ):
        video_id = frames_dir.parent.name
        label = annotations.get(video_id) if source.labels_file is not None else source.default_label
        if label is None:
            LOGGER.warning("Skipping ShanghaiTech video without an annotation: %s", video_id)
            continue
        frames = _frames_from_directory(frames_dir)
        if frames:
            yield VideoSample(
                source.name,
                source.split,
                label,
                video_id,
                "frames",
                frames_dir,
                frames,
            )


def _video_file_samples(config: DatasetConfig, source: SourceConfig) -> Iterable[VideoSample]:
    if not source.default_label:
        raise DatasetLayoutError(f"Video-file source {source.name!r} requires default_label.")
    for video in sorted(
        (item for item in source.path.rglob("*")
         if item.is_file() and item.suffix.casefold() in VIDEO_EXTENSIONS),
        key=_path_key,
    ):
        yield VideoSample(
            source.name, source.split, source.default_label,
            video.relative_to(source.path).as_posix(), "video", video
        )


def _ucf_frame_groups(source: SourceConfig) -> dict[tuple[str, str], tuple[Path, ...]]:
    train_dir = source.path / "Train" if (source.path / "Train").is_dir() else source.path
    if not train_dir.is_dir():
        raise DatasetLayoutError(f"UCF-Crime directory does not exist: {train_dir}")
    groups: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for category_dir in sorted((item for item in train_dir.iterdir() if item.is_dir()), key=_path_key):
        for frame in _frames_from_directory(category_dir):
            match = _FRAME_SUFFIX.match(frame.stem)
            if not match:
                LOGGER.warning("Skipping UCF frame with no numeric suffix: %s", frame)
                continue
            groups[(category_dir.name, match.group("video"))].append(frame)
    if not groups:
        raise DatasetLayoutError(f"No grouped UCF image frames found below: {train_dir}")
    return {key: tuple(sorted(value, key=_path_key)) for key, value in sorted(groups.items())}


def _frames_from_directory(directory: Path) -> tuple[Path, ...]:
    """Return direct image children, supporting an optional nested frames/ directory."""
    direct = tuple(sorted((item for item in directory.iterdir() if _is_image(item)), key=_path_key))
    if direct:
        return direct
    nested = directory / "frames"
    if nested.is_dir():
        return tuple(sorted((item for item in nested.iterdir() if _is_image(item)), key=_path_key))
    return ()


def _is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS


def _path_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.casefold() for part in _NATURAL_PARTS.split(path.name)]
