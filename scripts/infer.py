"""CLI entry point for running VideoMAE video aggression inference on video files, folders, or live webcams."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.inference import InferenceEngine
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.training import CheckpointManager

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for VideoMAE model inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained model checkpoint file (.pt).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
        help="Path to dataset configuration YAML.",
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Input video file path, frame folder directory, or camera index (e.g. '0' for webcam).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to save annotated video output (e.g. outputs/annotated_video.mp4).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=4,
        help="Sliding window frame stride (default: 4).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device (default: auto).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run real-time or file-based inference pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        dataset_config = DatasetConfig.load(args.config)
        device_str = args.device
        if device_str == "auto":
            try:
                import torch
                device_str = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device_str = "cpu"

        LOGGER.info("Initializing VideoMAE model...")
        model = AURAVideoMAEClassifier(
            num_classes=len(dataset_config.labels),
            id2label={idx: label for label, idx in dataset_config.labels.items()},
            label2id=dataset_config.labels,
        )

        LOGGER.info("Loading checkpoint: %s", args.checkpoint)
        checkpoint_manager = CheckpointManager(args.checkpoint.parent)
        checkpoint_manager.load_checkpoint(args.checkpoint, model, device=device_str)

        engine = InferenceEngine(model=model, config=dataset_config, device=device_str)

        # Case 1: Webcam camera index
        if args.source.isdigit():
            cam_idx = int(args.source)
            LOGGER.info("Launching live webcam stream on camera %d...", cam_idx)
            engine.process_webcam(camera_index=cam_idx, output_path=args.output, stride=args.stride)
            return 0

        source_path = Path(args.source).resolve()

        # Case 2: Video File
        if source_path.is_file():
            LOGGER.info("Processing video file: %s", source_path)
            out = engine.process_video(source_path, output_path=args.output, stride=args.stride)
            if engine.last_prediction is not None:
                prediction = engine.last_prediction
                print(f"Final window: {prediction.class_name} ({prediction.confidence:.1%})")
            if out:
                print(f"Saved annotated video to: {out}")
            return 0

        # Case 3: Folder of frame images
        if source_path.is_dir():
            LOGGER.info("Processing image frames folder: %s", source_path)
            image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            frame_files = sorted([p for p in source_path.iterdir() if p.suffix.casefold() in image_extensions])
            if not frame_files:
                LOGGER.error("No image files found in folder: %s", source_path)
                return 2

            from PIL import Image
            import numpy as np

            if len(frame_files) > engine.clip_length:
                indices = np.linspace(0, len(frame_files) - 1, num=engine.clip_length, dtype=np.int64)
                selected_files = [frame_files[idx] for idx in indices]
            else:
                selected_files = frame_files

            images = [Image.open(p).convert("RGB") for p in selected_files]
            pred = engine.predict_clip(images)

            print("\n--- Folder Prediction Summary ---")
            print(f"Folder:      {source_path}")
            print(f"Class:       {pred.class_name} ({pred.class_id})")
            print(f"Confidence:  {pred.confidence * 100:.2f}%")
            print("Probabilities:")
            for label, prob in pred.probabilities.items():
                print(f"  {label:15}: {prob * 100:6.2f}%")
            return 0

        LOGGER.error("Invalid source specified: %s", args.source)
        return 2

    except (ConfigurationError, ModelError, FileNotFoundError, RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
