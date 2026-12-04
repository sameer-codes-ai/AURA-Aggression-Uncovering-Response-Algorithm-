"""Regression tests for video-level partitioning."""

import json
from pathlib import Path

from PIL import Image
import pytest

from aura.dataset import AURAVideoDataset, DatasetLoadError
from aura.splits import build_splits, write_splits


def test_manifest_partitions_whole_videos(tmp_path: Path) -> None:
    for number in range(8):
        clip = tmp_path / "train" / "Normal" / f"clip_{number}"
        clip.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(clip / "000001.jpg")
        (clip / "metadata.json").write_text(json.dumps({
            "label": "Normal", "label_id": 0, "source": "fixture", "source_video_id": str(number),
        }), encoding="utf-8")

    with pytest.raises(DatasetLoadError, match="val"):
        AURAVideoDataset(tmp_path, split="val")

    settings = {"seed": 42, "val_fraction": 0.25, "test_fraction": 0.25}
    splits = build_splits(tmp_path, **settings)
    assert splits == build_splits(tmp_path, **settings)
    write_splits(tmp_path, splits, **settings)
    paths = [
        {item.clip_dir for item in AURAVideoDataset(tmp_path, split=name).samples}
        for name in ("train", "val", "test")
    ]
    assert [len(group) for group in paths] == [4, 2, 2]
    assert len(set.union(*paths)) == 8

    splits["test"].append(splits["train"][0])
    write_splits(tmp_path, splits, **settings)
    with pytest.raises(DatasetLoadError, match="duplicate"):
        AURAVideoDataset(tmp_path, split="test")
