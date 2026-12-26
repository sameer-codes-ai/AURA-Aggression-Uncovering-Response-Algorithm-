"""Build deterministic, disjoint splits over existing processed video clips."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from aura.config import DatasetConfig
from aura.dataset_sources import IMAGE_EXTENSIONS, read_video_labels

SPLIT_NAMES = ("train", "val", "test")
MANIFEST_NAME = "splits.json"


def _digest(data: Any) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def _read_manifest(target: Path) -> dict[str, Any]:
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") not in (1, 2):
        raise ValueError(f"Unsupported split manifest: {target}")
    return data


def split_fingerprint(root: Path, manifest_path: Path | None = None) -> str | None:
    """Identify the manifest; read_split verifies each selected clip against its recorded hashes."""
    target = Path(manifest_path) if manifest_path is not None else root / MANIFEST_NAME
    if manifest_path is None and not target.is_file():
        return None
    data = _read_manifest(target)
    if data["version"] == 1:
        # Match original Windows checkpoints even on a checkout with LF newlines.
        text = target.read_text(encoding="utf-8")
        return sha256(text.replace("\n", "\r\n").encode("utf-8")).hexdigest()
    return _digest(data)


def split_fingerprint_matches(
    root: Path, saved: str | None, manifest_path: Path | None = None
) -> bool:
    """Accept historical LF or CRLF byte digests only for version-one manifests."""
    if not saved:
        return False
    actual = split_fingerprint(root, manifest_path)
    if actual is None or saved == actual:
        return actual is not None
    target = Path(manifest_path) if manifest_path is not None else root / MANIFEST_NAME
    if _read_manifest(target)["version"] != 1:
        return False
    return saved == sha256(target.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _clip_record(
    path: Path, count: int | None, size: int | None, labels: dict[str, int] | None,
    *, decode: bool,
) -> dict[str, Any]:
    """Hash the exact ordered inputs without depending on filenames or JSON formatting."""
    meta = json.loads(path.read_text(encoding="utf-8"))
    fields = ("source", "source_video_id", "label")
    if not isinstance(meta, dict) or not all(
        isinstance(meta.get(key), str) and meta[key].strip() for key in fields
    ):
        raise ValueError(f"Clip metadata is missing source, source_video_id, or label: {path}")
    label = meta["label"]
    if (path.parent.parent.name != label or type(meta.get("label_id")) is not int
            or (labels is not None and labels.get(label) != meta["label_id"])):
        raise ValueError(f"Clip label or label_id does not match its folder or taxonomy: {path}")
    if count is not None and meta.get("clip_length") != count:
        raise ValueError(f"Unexpected clip_length in {path}")
    if size is not None and meta.get("image_size") != size:
        raise ValueError(f"Unexpected image_size in {path}")

    frames = sorted(p for p in path.parent.iterdir()
                    if p.suffix.casefold() in IMAGE_EXTENSIONS and p.is_file())
    if not frames or (count is not None and len(frames) != count):
        raise ValueError(f"Unexpected number of frames ({len(frames)}) in {path.parent}")
    digest = sha256()
    for frame in frames:
        payload = frame.read_bytes()
        if decode:
            with Image.open(BytesIO(payload)) as image:
                if image.mode != "RGB" or (size is not None and image.size != (size, size)):
                    raise ValueError(f"Unexpected frame size or color mode: {frame}")
                image.load()
        digest.update(sha256(payload).digest())
    return {
        **{key: meta[key] for key in fields}, "label_id": meta["label_id"],
        "metadata_sha256": _digest(meta), "frames_sha256": digest.hexdigest(),
    }


def _inventory(
    root: Path, config: DatasetConfig | None
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    """Quarantine ambiguous labels and keep at most one occurrence of each input sequence."""
    annotations: dict[str, dict[str, str]] = {"shanghaitech": {}}
    if config is not None:
        for name, source in config.sources.items():
            if source.source_type == "shanghaitech_frames":
                csv_path = source.labels_file
                annotations[name] = (
                    read_video_labels(config, csv_path) if csv_path and csv_path.is_file() else {}
                )

    def inspect(path: Path) -> dict[str, Any]:
        return _clip_record(
            path, config.clip_length if config else None, config.image_size if config else None,
            config.labels if config else None, decode=True,
        )

    paths = sorted(p for p in (root / "train").glob("*/*/metadata.json")
                   if not p.parent.name.startswith("."))
    seen: set[tuple[str, str]] = set()
    groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    excluded: dict[str, dict[str, str]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path, record in zip(paths, pool.map(inspect, paths)):
            relative = path.relative_to(root).as_posix()
            source, video = record["source"], record["source_video_id"]
            identity = (source, video)
            if identity in seen:
                raise ValueError(f"Duplicate source video in processed data: {identity}")
            seen.add(identity)
            if source in annotations and annotations[source].get(video) != record["label"]:
                excluded[relative] = {"reason": "unverified_shanghaitech"}
                continue
            groups[record["frames_sha256"]][relative] = record

    clips = {}
    for digest, group in groups.items():
        if len({r["label"] for r in group.values()}) > 1:
            for entry in group:
                excluded[entry] = {"reason": "conflicting_labels", "frames_sha256": digest}
            continue
        kept = min(group)
        clips[kept] = group[kept]
        for entry in group.keys() - {kept}:
            excluded[entry] = {"reason": "duplicate", "kept": kept}
    return clips, excluded


def _partition(
    clips: dict[str, dict[str, Any]], seed: int, val_fraction: float, test_fraction: float,
) -> dict[str, list[str]]:
    """Stratify whole source videos by source and label, keeping small groups in train."""
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than one.")
    groups: dict[tuple[str, str], list[tuple[bytes, str]]] = defaultdict(list)
    for entry, record in clips.items():
        source, video = record["source"], record["source_video_id"]
        rank = sha256(json.dumps((seed, source, video)).encode("utf-8")).digest()
        groups[(source, record["label"])].append((rank, entry))

    splits: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for items in groups.values():
        paths = [path for _, path in sorted(items)]
        count = len(paths)
        n_val = min(count - 2, max(1, round(count * val_fraction))) if count >= 3 else 0
        n_test = min(count - n_val - 1, max(1, round(count * test_fraction))) if count >= 3 else 0
        splits["val"].extend(paths[:n_val])
        splits["test"].extend(paths[n_val : n_val + n_test])
        splits["train"].extend(paths[n_val + n_test :])
    if any(not paths for paths in splits.values()):
        raise ValueError("Processed data must produce nonempty train, validation, and test splits.")
    return {name: sorted(paths) for name, paths in splits.items()}


def build_splits(
    root: Path, *, seed: int = 42, val_fraction: float = 0.15, test_fraction: float = 0.15
) -> dict[str, list[str]]:
    """Return deduplicated assignments for callers using the legacy split-only API."""
    clips, _ = _inventory(root, None)
    return _partition(clips, seed, val_fraction, test_fraction)


def build_manifest(
    config: DatasetConfig, *, seed: int = 42, val_fraction: float = 0.15, test_fraction: float = 0.15
) -> dict[str, Any]:
    """Build a versioned, content-addressed manifest without editing processed clips."""
    clips, excluded = _inventory(config.processed_dir, config)
    return {
        "version": 2, "seed": seed, "val_fraction": val_fraction, "test_fraction": test_fraction,
        "labels": dict(config.labels), "clip_length": config.clip_length,
        "image_size": config.image_size, "clips": clips, "excluded": excluded,
        "splits": _partition(clips, seed, val_fraction, test_fraction),
    }


def write_manifest(target: Path, data: dict[str, Any], *, overwrite: bool = False) -> Path:
    """Publish the manifest atomically without copying frame data."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f".{target.name}.{uuid4().hex}.partial")
    try:
        with partial.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.write("\n")
        if overwrite:
            partial.replace(target)
        elif os.name == "nt":
            # Windows rename refuses existing destinations and needs no hard-link privileges.
            partial.rename(target)
        else:
            # Link an already complete file and fail atomically if another writer got there first.
            target.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)
    return target


def write_splits(root: Path, splits: dict[str, list[str]], *, seed: int,
                 val_fraction: float, test_fraction: float) -> Path:
    """Retain the historical version-one assignment writer for existing API users."""
    return write_manifest(
        root / MANIFEST_NAME,
        {"version": 1, "seed": seed, "val_fraction": val_fraction,
         "test_fraction": test_fraction, "splits": splits},
        overwrite=True,
    )


def _verify_content(
    root: Path, data: dict[str, Any], entries: set[str], selected: list[Path],
    config: DatasetConfig | None,
) -> None:
    clips, labels = data.get("clips"), data.get("labels")
    count, size = data.get("clip_length"), data.get("image_size")
    if (not isinstance(clips, dict) or set(clips) != entries or not isinstance(labels, dict)
            or not labels or type(count) is not int or count < 1 or type(size) is not int or size < 1):
        raise ValueError("Invalid content manifest or missing clip records.")
    if config and (config.labels != labels or config.clip_length != count or config.image_size != size):
        raise ValueError("Manifest labels or input geometry differ from the dataset configuration.")

    seen: set[str] = set()
    sources: set[tuple[str, str]] = set()
    for entry, record in clips.items():
        if not isinstance(record, dict):
            raise ValueError(f"Invalid clip record: {entry}")
        digest = record.get("frames_sha256")
        identity = (record.get("source"), record.get("source_video_id"))
        if (not isinstance(digest, str) or len(digest) != 64 or digest in seen
                or not all(isinstance(value, str) and value for value in identity)
                or identity in sources):
            raise ValueError(f"Invalid or duplicate content or source video: {entry}")
        seen.add(digest)
        sources.add(identity)

    def verify(path: Path) -> None:
        entry = path.relative_to(root).as_posix()
        if _clip_record(path, count, size, labels, decode=False) != clips[entry]:
            raise ValueError(f"Clip frames or metadata changed since the split was built: {entry}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(verify, selected):
            pass


def read_split(
    root: Path, split: str, manifest_path: Path | None = None, *, config: DatasetConfig | None = None,
) -> list[Path]:
    """Validate all memberships and the requested split's actual metadata and frame contents."""
    target = Path(manifest_path) if manifest_path is not None else root / MANIFEST_NAME
    data = _read_manifest(target)
    entries = data.get("splits")
    if not isinstance(entries, dict) or set(entries) != set(SPLIT_NAMES) or split not in entries:
        raise ValueError(f"Malformed split manifest or unknown split {split!r}: {target}")
    seen: set[Path] = set()
    selected: list[Path] = []
    for name, paths in entries.items():
        if not isinstance(paths, list) or not paths:
            raise ValueError(f"Missing or empty split {name!r} in {target}")
        for entry in paths:
            if not isinstance(entry, str):
                raise ValueError(f"Invalid clip entry in {target}")
            relative = Path(entry)
            if (relative.anchor or ".." in relative.parts or len(relative.parts) != 4
                    or relative.parts[0] != "train" or relative.name != "metadata.json"
                    or relative in seen):
                raise ValueError(f"Unsafe or duplicate clip entry in {target}: {entry!r}")
            seen.add(relative)
            if name == split:
                selected.append(root / relative)
    if data["version"] == 2:
        _verify_content(root, data, {p.as_posix() for p in seen}, selected, config)
    return selected
