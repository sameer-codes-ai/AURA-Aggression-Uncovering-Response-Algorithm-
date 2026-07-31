"""AURA reusable components for video aggression detection."""

from aura.dataset import AURAVideoDataset, DatasetLoadError, collate_video_clips, create_dataloader

__version__ = "0.1.0"

__all__ = [
    "AURAVideoDataset",
    "DatasetLoadError",
    "collate_video_clips",
    "create_dataloader",
]