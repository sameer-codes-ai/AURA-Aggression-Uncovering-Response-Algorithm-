"""CLI entry point for VideoMAE attention heatmap visualization and publication figure generation."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.dataset_sources import IMAGE_EXTENSIONS
from aura.inference import InferenceEngine
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.preprocessing import read_video_frames, uniform_indices
from aura.training import CheckpointManager
from aura.visualization import AttentionVisualizer, plot_roc_pr_curves, plot_training_history

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for visualization tool."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "best.pt",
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
        type=Path,
        default=None,
        help="Path to input video file or clip directory for attention heatmaps.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "visualizations",
        help="Directory to save generated plots and attention clips.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=["attention", "curves", "roc-pr", "all"],
        help="Visualization mode (default: all).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device (default: auto).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")
    parser.add_argument("--history", type=Path, default=PROJECT_ROOT / "logs" / "history.json",
                        help="Epoch history written by scripts/train.py.")
    parser.add_argument("--predictions", type=Path, default=PROJECT_ROOT / "outputs" / "predictions.json",
                        help="Class probabilities written by scripts/evaluate.py.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run visualization pipeline."""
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

        args.output_dir.mkdir(parents=True, exist_ok=True)
        generated_files: dict[str, Path] = {}

        if args.mode == "attention" and args.source is None:
            raise ValueError("--mode attention requires --source.")
        if args.mode in {"attention", "all"} and args.source:
            LOGGER.info("Generating VideoMAE self-attention heatmap for: %s", args.source)
            if not args.checkpoint.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
            if args.source.is_dir():
                from PIL import Image

                paths = sorted(p for p in args.source.iterdir()
                               if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS)
                if not paths:
                    raise ValueError(f"Frame directory is empty: {args.source}")
                images = []
                for index in uniform_indices(len(paths), dataset_config.clip_length):
                    with Image.open(paths[index]) as image:
                        images.append(image.convert("RGB"))
            elif args.source.is_file():
                images = read_video_frames(args.source, dataset_config.clip_length)
            else:
                raise FileNotFoundError(f"Source not found: {args.source}")
            model = AURAVideoMAEClassifier(
                num_classes=len(dataset_config.labels),
                id2label={idx: label for label, idx in dataset_config.labels.items()},
                label2id=dataset_config.labels,
            )
            manager = CheckpointManager(args.checkpoint.parent)
            manager.load_checkpoint(args.checkpoint, model, device=device_str)
            engine = InferenceEngine(model=model, config=dataset_config, device=device_str)
            attn_out = args.output_dir / f"attention_{args.source.stem}.mp4"
            AttentionVisualizer(engine, device=device_str).generate_attention_clip(images, attn_out)
            generated_files["attention_clip"] = attn_out

        # 2. Training Curves
        if args.mode in {"curves", "all"}:
            LOGGER.info("Generating training and validation loss/accuracy curves...")
            history = json.loads(args.history.read_text(encoding="utf-8"))
            if not isinstance(history, list) or not history:
                raise ValueError(f"Training history is empty or invalid: {args.history}")
            generated_files.update(plot_training_history(history, args.output_dir))

        # 3. ROC & PR Curves
        if args.mode in {"roc-pr", "all"}:
            LOGGER.info("Generating publication ROC and Precision-Recall curves...")
            predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
            generated_files.update(plot_roc_pr_curves(
                predictions["y_true"], predictions["y_probs"],
                target_names=predictions["target_names"], output_dir=args.output_dir,
            ))

        print("\n--- Visualization Bundle Generated ---")
        for key, path in generated_files.items():
            print(f"  {key:25}: {path}")
        print(f"Saved publication figures to: {args.output_dir}")
        return 0

    except (ConfigurationError, ModelError, OSError, RuntimeError, KeyError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
