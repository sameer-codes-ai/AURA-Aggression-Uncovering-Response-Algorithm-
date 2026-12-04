"""Build deterministic, disjoint splits over existing processed video clips."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

SPLIT_NAMES = ("train", "val", "test")
MANIFEST_NAME = "splits.json"


def split_fingerprint(root: Path) -> str | None:
    """Identify assignments used by a checkpoint or report."""
    path = root / MANIFEST_NAME
    return sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def build_splits(
    root: Path, *, seed: int = 42, val_fraction: float = 0.15, test_fraction: float = 0.15
) -> dict[str, list[str]]:
    """Stratify whole source videos by source and label, keeping small groups in train."""
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than one.")
    groups: dict[tuple[str, str], list[tuple[bytes, str]]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for path in (root / "train").glob("*/*/metadata.json"):
        if path.parent.name.startswith("."):
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        source, video, label = (data.get(key) for key in ("source", "source_video_id", "label"))
        if not all(isinstance(value, str) and value for value in (source, video, label)):
            raise ValueError(f"Clip metadata is missing source, source_video_id, or label: {path}")
        identity = (source, video)
        if identity in seen:
            raise ValueError(f"Duplicate source video in processed data: {identity}")
        seen.add(identity)
        rank = sha256(json.dumps((seed, source, video)).encode("utf-8")).digest()
        groups[(source, label)].append((rank, path.relative_to(root).as_posix()))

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


def write_splits(root: Path, splits: dict[str, list[str]], *, seed: int,
                 val_fraction: float, test_fraction: float) -> Path:
    """Publish the complete manifest atomically without copying frame data."""
    target = root / MANIFEST_NAME
    partial = root / f".{MANIFEST_NAME}.{uuid4().hex}.partial"
    try:
        with partial.open("x", encoding="utf-8") as handle:
            json.dump({"version": 1, "seed": seed, "val_fraction": val_fraction,
                       "test_fraction": test_fraction, "splits": splits}, handle, indent=2)
            handle.write("\n")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def read_split(root: Path, split: str) -> list[Path]:
    """Validate all manifest membership before returning the requested metadata paths."""
    target = root / MANIFEST_NAME
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"Unsupported split manifest: {target}")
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
    return selected
