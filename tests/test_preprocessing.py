from __future__ import annotations

from pathlib import Path

from PIL import Image

from aura.config import DatasetConfig
from aura.dataset_sources import iter_all_samples
from aura.preprocessing import process_samples, uniform_indices


def _write_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 8), color).save(path)


def _write_config(root: Path) -> DatasetConfig:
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
label_aliases:
  normal: Normal
sources:
  real_life:
    type: folder_per_video
    path: datasets/RealLife
    split: train
    categories:
      Normal: Normal
""".lstrip(),
        encoding="utf-8",
    )
    return DatasetConfig.load(config_path)


def test_uniform_indices_repeat_short_videos() -> None:
    assert uniform_indices(3, 5) == (0, 0, 1, 1, 2)
    assert uniform_indices(5, 3) == (0, 2, 4)


def test_processing_creates_video_mae_clip(tmp_path: Path) -> None:
    config = _write_config(tmp_path)
    frame_dir = tmp_path / "datasets" / "RealLife" / "Normal" / "NV_1" / "frames"
    for index in range(3):
        _write_image(frame_dir / f"frame{index:04d}.jpg", (index * 20, 0, 0))

    summary = process_samples(config, iter_all_samples(config, ["real_life"]))
    assert (summary.written, summary.skipped, summary.failed) == (1, 0, 0)
    output = summary.results[0].output_path
    assert sorted(path.name for path in output.glob("*.jpg")) == [
        "000001.jpg",
        "000002.jpg",
        "000003.jpg",
        "000004.jpg",
    ]
    with Image.open(output / "000001.jpg") as image:
        assert image.size == (10, 10)
    assert '"label": "Normal"' in (output / "metadata.json").read_text(encoding="utf-8")

    second_run = process_samples(config, iter_all_samples(config, ["real_life"]))
    assert (second_run.written, second_run.skipped, second_run.failed) == (0, 1, 0)
