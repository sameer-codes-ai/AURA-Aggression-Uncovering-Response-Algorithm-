from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

from aura.config import DatasetConfig
from aura.dataset_sources import inspect_sources, iter_all_samples, organize_ucf_frames
from aura.preprocessing import PreprocessingError, process_samples


def test_recursive_source_ids_include_directory_and_extension(tmp_path: Path) -> None:
    yaml = _write_config(tmp_path)
    yaml.write_text(
        "labels: {Normal: 0}\nsources:\n  cameras:\n    type: video_files\n"
        "    path: cameras\n    default_label: Normal\n", encoding="utf-8"
    )
    for name in ("one/feed.mp4", "two/feed.mp4", "one/feed.avi"):
        video = tmp_path / "cameras" / name
        video.parent.mkdir(parents=True, exist_ok=True)
        video.touch()
    config = DatasetConfig.load(yaml)
    videos = list(iter_all_samples(config))
    plan = process_samples(config, videos, dry_run=True)
    assert len({result.output_path for result in plan.results}) == 3
    with pytest.raises(PreprocessingError, match="same clip"):
        process_samples(config, [videos[0], videos[0]], workers=2)


@pytest.mark.parametrize("ids", ["0, Abuse: 2", "-1", "true"])
def test_config_rejects_invalid_class_ids(tmp_path: Path, ids: str) -> None:
    yaml = _write_config(tmp_path)
    yaml.write_text("labels: {Normal: " + ids + "}", encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        DatasetConfig.load(yaml)


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 8), color).save(path)


def _write_config(root: Path) -> Path:
    config_dir = root / "configs"
    config_dir.mkdir()
    config_path = config_dir / "dataset.yaml"
    config_path.write_text(
        """
image_size: 10
clip_length: 4
processed_dir: processed
organized_ucf_dir: datasets/organized/ucf
labels:
  Normal: 0
  Abuse: 1
label_aliases:
  normal: Normal
  nonviolence: Normal
  abuse: Abuse
sources:
  real_life:
    type: folder_per_video
    path: datasets/RealLife
    split: train
    categories:
      NonViolenceP: Normal
  ucf_crime:
    type: ucf_mixed_frames
    path: datasets/UCF-Crime
    split: train
""".lstrip(),
        encoding="utf-8",
    )
    return config_path


def test_ucf_frames_are_grouped_and_organised(tmp_path: Path) -> None:
    config = DatasetConfig.load(_write_config(tmp_path))
    class_dir = tmp_path / "datasets" / "UCF-Crime" / "Train" / "Abuse"
    _write_image(class_dir / "Abuse001_x264_10.png", (10, 0, 0))
    _write_image(class_dir / "Abuse001_x264_0.png", (0, 10, 0))
    _write_image(class_dir / "Abuse002_x264_0.png", (0, 0, 10))

    ucf_samples = list(iter_all_samples(config, ["ucf_crime"]))
    assert [sample.video_id for sample in ucf_samples] == ["Abuse/Abuse001_x264", "Abuse/Abuse002_x264"]
    assert [path.name for path in ucf_samples[0].frame_paths] == [
        "Abuse001_x264_0.png",
        "Abuse001_x264_10.png",
    ]
    assert ucf_samples[0].label == "Abuse"

    summary = organize_ucf_frames(config)
    assert summary.videos_written == 2
    assert summary.frames_written == 3
    assert (summary.output_dir / "Abuse" / "Abuse001_x264" / "Abuse001_x264_0.png").is_file()


def test_inspection_reads_folder_per_video_layout(tmp_path: Path) -> None:
    config = DatasetConfig.load(_write_config(tmp_path))
    frame_dir = tmp_path / "datasets" / "RealLife" / "NonViolenceP" / "NV_1" / "frames"
    for index in range(3):
        _write_image(frame_dir / f"frame{index:04d}.jpg", (index * 20, 0, 0))

    report = inspect_sources(config, ["real_life"])[0]
    assert report.videos == 1
    assert report.frames == 3
    assert report.labels == {"Normal": 1}
