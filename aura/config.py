"""Configuration loading and canonical label handling for AURA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when the dataset configuration is incomplete or inconsistent."""


def normalize_label(value: str) -> str:
    """Return a comparison-safe form of a dataset category name."""
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


@dataclass(frozen=True, slots=True)
class SourceConfig:
    """A configured raw dataset source."""

    name: str
    source_type: str
    path: Path
    split: str
    categories: dict[str, str]
    default_label: str | None = None
    labels_file: Path | None = None


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """Validated settings shared by all dataset preparation commands."""

    project_root: Path
    image_size: int
    clip_length: int
    processed_dir: Path
    organized_ucf_dir: Path
    labels: dict[str, int]
    label_aliases: dict[str, str]
    sources: dict[str, SourceConfig]

    @classmethod
    def load(cls, config_path: str | Path) -> "DatasetConfig":
        """Load and validate a YAML configuration file."""
        path = Path(config_path).resolve()
        if not path.is_file():
            raise ConfigurationError(f"Configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ConfigurationError("Dataset configuration must contain a YAML mapping.")

        project_root = path.parent.parent
        labels = _string_int_mapping(raw.get("labels"), "labels")
        if not labels:
            raise ConfigurationError("At least one unified label must be configured.")
        if (any(type(value) is not int for value in labels.values())
                or set(labels.values()) != set(range(len(labels)))):
            raise ConfigurationError("Label IDs must be unique contiguous integers starting at zero.")

        aliases = _string_mapping(raw.get("label_aliases", {}), "label_aliases")
        normalized_aliases = {normalize_label(key): value for key, value in aliases.items()}
        for label in labels:
            normalized_aliases.setdefault(normalize_label(label), label)
        invalid_aliases = set(normalized_aliases.values()) - set(labels)
        if invalid_aliases:
            raise ConfigurationError(
                f"Label aliases reference unknown unified labels: {sorted(invalid_aliases)}"
            )

        sources_raw = raw.get("sources", {})
        if not isinstance(sources_raw, dict):
            raise ConfigurationError("sources must be a mapping keyed by source name.")
        sources = {
            name: _parse_source(name, value, project_root, labels)
            for name, value in sources_raw.items()
        }

        image_size = _positive_int(raw.get("image_size", 224), "image_size")
        clip_length = _positive_int(raw.get("clip_length", 16), "clip_length")
        return cls(
            project_root=project_root,
            image_size=image_size,
            clip_length=clip_length,
            processed_dir=_resolve_path(raw.get("processed_dir", "processed"), project_root),
            organized_ucf_dir=_resolve_path(
                raw.get("organized_ucf_dir", "datasets/organized/ucf"), project_root
            ),
            labels=labels,
            label_aliases=normalized_aliases,
            sources=sources,
        )

    def canonical_label(self, raw_label: str) -> str:
        """Map a source category to a configured unified label."""
        try:
            return self.label_aliases[normalize_label(raw_label)]
        except KeyError as error:
            raise ConfigurationError(
                f"No unified-label mapping exists for source category {raw_label!r}. "
                "Add it to label_aliases in configs/dataset.yaml."
            ) from error

    def selected_sources(self, names: list[str] | None = None) -> list[SourceConfig]:
        """Return configured sources, validating an optional source filter."""
        if not names:
            return list(self.sources.values())
        unknown = sorted(set(names) - set(self.sources))
        if unknown:
            raise ConfigurationError(f"Unknown source name(s): {', '.join(unknown)}")
        return [self.sources[name] for name in names]


def _parse_source(
    name: Any, value: Any, project_root: Path, labels: dict[str, int]
) -> SourceConfig:
    if not isinstance(name, str) or not isinstance(value, dict):
        raise ConfigurationError("Each source must have a string name and mapping value.")
    source_type = value.get("type")
    source_path = value.get("path")
    if not isinstance(source_type, str) or not isinstance(source_path, str):
        raise ConfigurationError(f"Source {name!r} requires string type and path fields.")
    categories = _string_mapping(value.get("categories", {}), f"sources.{name}.categories")
    invalid_categories = set(categories.values()) - set(labels)
    if invalid_categories:
        raise ConfigurationError(
            f"Source {name!r} categories use unknown labels: {sorted(invalid_categories)}"
        )
    default_label = value.get("default_label")
    if default_label is not None and default_label not in labels:
        raise ConfigurationError(f"Source {name!r} has an unknown default_label: {default_label!r}")
    return SourceConfig(
        name=name,
        source_type=source_type,
        path=_resolve_path(source_path, project_root),
        split=str(value.get("split", "train")),
        categories=categories,
        default_label=default_label,
        labels_file=(
            _resolve_path(value["labels_file"], project_root)
            if value.get("labels_file") is not None else None
        ),
    )


def _resolve_path(value: Any, project_root: Path) -> Path:
    if not isinstance(value, str):
        raise ConfigurationError("Configured paths must be strings.")
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _string_mapping(value: Any, field_name: str) -> dict[str, str]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise ConfigurationError(f"{field_name} must be a string-to-string mapping.")
    return dict(value)


def _string_int_mapping(value: Any, field_name: str) -> dict[str, int]:
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, int) for key, item in value.items()
    ):
        raise ConfigurationError(f"{field_name} must be a string-to-integer mapping.")
    return dict(value)


def _positive_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or value < 1:
        raise ConfigurationError(f"{field_name} must be a positive integer.")
    return value
