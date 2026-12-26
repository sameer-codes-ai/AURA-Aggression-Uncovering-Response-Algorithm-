"""Regression tests for video-level partitioning."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
import pytest

from aura.config import DatasetConfig
from aura.dataset import AURAVideoDataset, DatasetLoadError
from aura.splits import (
    build_manifest, build_splits, read_split, split_fingerprint, split_fingerprint_matches,
    write_manifest, write_splits,
)
from scripts import prepare_dataset


def test_manifest_partitions_whole_videos(tmp_path: Path) -> None:
    for number in range(8):
        clip = tmp_path / "train" / "Normal" / f"clip_{number}"
        clip.mkdir(parents=True)
        Image.new("RGB", (8, 8), (number * 28, 0, 0)).save(clip / "000001.jpg")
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


def _clip(
    config: DatasetConfig, clip_id: str, color: int,
    label: str = "Normal", source: str = "fixture",
) -> Path:
    clip = config.processed_dir / "train" / label / clip_id
    clip.mkdir(parents=True)
    for i in range(config.clip_length):
        image = Image.new("RGB", (8, 8), (color, i, 0))
        image.save(clip / f"{i:06}.png")
    path = clip / "metadata.json"
    path.write_text(json.dumps({
        "source": source, "source_video_id": clip_id, "label": label,
        "label_id": config.labels[label], "clip_length": 2, "image_size": 8,
    }), encoding="utf-8")
    return path


@pytest.fixture
def config(tmp_path: Path) -> DatasetConfig:
    path = tmp_path / "configs" / "dataset.yaml"
    path.parent.mkdir()
    path.write_text(
        "labels: {Normal: 0, Abuse: 1}\n"
        "image_size: 8\nclip_length: 2\n"
        "sources:\n"
        "  shanghaitech:\n"
        "    type: shanghaitech_frames\n"
        "    path: datasets/campus\n"
        "    labels_file: labels.csv\n",
        encoding="utf-8",
    )
    result = DatasetConfig.load(path)
    for i in range(6):
        _clip(result, f"clip_{i}", i)
    return result


def test_clean_manifest_excludes_conflicting_and_unverified_examples(config: DatasetConfig) -> None:
    root = config.processed_dir
    _clip(config, "duplicate", 0)
    _clip(config, "conflict", 1, label="Abuse")
    _clip(config, "campus", 7, source="shanghaitech")
    original = root / "splits.json"
    original.write_bytes(b"historical assignments")
    target = config.project_root / "another" / "manifest.json"
    argv = ["--config", str(config.project_root / "configs/dataset.yaml"),
            "split", "--clean", "--manifest", str(target)]
    assert prepare_dataset.main(argv) == 0
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data == build_manifest(config)
    assert len(data["clips"]) == 5
    assert Counter(e["reason"] for e in data["excluded"].values()) == {
        "duplicate": 1, "conflicting_labels": 2, "unverified_shanghaitech": 1
    }
    assert all((root / path).is_file() for path in data["excluded"])
    assert original.read_bytes() == b"historical assignments"
    assert prepare_dataset.main(argv) == 2
    with pytest.raises(FileExistsError):
        write_manifest(target, data)
    assert len(AURAVideoDataset(root, "val", manifest_path=target, config=config)) == 1
    (config.project_root / "labels.csv").write_text("video_id,label\ncampus,Abuse\n", encoding="utf-8")
    assert build_manifest(config)["excluded"] == data["excluded"]
    (config.project_root / "labels.csv").write_text("video_id,label\ncampus,Normal\n", encoding="utf-8")
    assert len(build_manifest(config)["clips"]) == 6


@pytest.mark.parametrize("change", ["label", "content", "count", "size", "metadata", "order"])
def test_content_drift_fails_closed(config: DatasetConfig, change: str) -> None:
    root = config.processed_dir
    data = build_manifest(config)
    target = write_manifest(root / "splits.json", data)
    path = root / data["splits"]["val"][0]
    frame = path.parent / "000001.png"
    if change == "label":
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["label_id"] = 1
        path.write_text(json.dumps(meta), encoding="utf-8")
    elif change == "content":
        Image.new("RGB", (8, 8), "white").save(frame)
    elif change == "count":
        frame.unlink()
    elif change == "size":
        Image.new("RGB", (9, 8), "white").save(frame)
    elif change == "metadata":
        meta = json.loads(path.read_text(encoding="utf-8"))
        meta["source"] = "other"
        path.write_text(json.dumps(meta), encoding="utf-8")
    else:
        (path.parent / "000000.png").rename(path.parent / "000002.png")

    with pytest.raises(ValueError):
        read_split(root, "val", target)
    if change in {"size", "count", "label"}:
        with pytest.raises(ValueError):
            build_manifest(config)
    else:
        assert build_manifest(config) != data


def test_duplicate_content_across_splits_is_rejected_even_on_train_read(config: DatasetConfig) -> None:
    root = config.processed_dir
    data = build_manifest(config)
    clips = data["clips"]
    test_clip = clips[data["splits"]["test"][0]]
    val_clip = clips[data["splits"]["val"][0]]
    val_clip["frames_sha256"] = test_clip["frames_sha256"]
    write_manifest(root / "splits.json", data)
    with pytest.raises(ValueError, match="duplicate content"):
        read_split(root, "train")


def test_fingerprints_normalize_json_and_support_legacy_checkpoints(config: DatasetConfig) -> None:
    root = config.processed_dir
    data = build_manifest(config)
    target = write_manifest(root / "splits.json", data)
    expected = split_fingerprint(root)
    target.write_bytes(json.dumps(data, indent=4).replace("\n", "\r\n").encode())
    assert split_fingerprint(root) == expected
    assert split_fingerprint_matches(root, expected)
    data["labels"] = {"Abuse": 0, "Normal": 1}
    write_manifest(target, data, overwrite=True)
    assert not split_fingerprint_matches(root, expected)
    with pytest.raises(ValueError, match="configuration"):
        read_split(root, "val", config=config)

    v1 = json.dumps({"version": 1, "splits": data["splits"]}, indent=2)
    crlf, lf = v1.replace("\n", "\r\n").encode(), v1.encode()
    for payload in (crlf, lf):
        target.write_bytes(payload)
        assert split_fingerprint(root) == sha256(crlf).hexdigest()
        assert split_fingerprint_matches(root, sha256(crlf).hexdigest())
        assert split_fingerprint_matches(root, sha256(lf).hexdigest())
        assert not split_fingerprint_matches(root, expected)


def test_loader_verification_fails_on_batch_error_or_empty_split(config, monkeypatch) -> None:
    def broken_loader(*args, **kwargs):
        raise RuntimeError("collation failed")

    monkeypatch.setattr(prepare_dataset, "create_dataloader", broken_loader)
    assert prepare_dataset._verify_loader(config, "train", 4) == 2
    (config.processed_dir / "val").mkdir()
    assert prepare_dataset._verify_loader(config, "val", 4) == 2
