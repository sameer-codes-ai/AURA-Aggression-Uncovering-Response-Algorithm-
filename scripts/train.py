"""CLI entry point for fine-tuning VideoMAE models for AURA video aggression classification."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

try:
    import yaml
    _YAML_AVAILABLE = True
except ImportError:
    _YAML_AVAILABLE = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.dataset import AURAVideoDataset, DatasetLoadError, create_dataloader
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.training import CheckpointManager, Trainer

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for VideoMAE fine-tuning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
        help="Path to dataset configuration YAML.",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "train.yaml",
        help="Path to training configuration YAML.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="DataLoader batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        default=None,
        help="Freeze VideoMAE backbone parameters.",
    )
    parser.add_argument(
        "--unfreeze-epoch",
        type=int,
        default=None,
        help="Epoch at which to unfreeze backbone for end-to-end fine-tuning.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory to save training checkpoints.",
    )
    parser.add_argument("--log-dir", type=Path, default=None, help="Directory for TensorBoard logs.")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path to checkpoint file to resume training from.",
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


def load_train_settings(train_config_path: Path) -> dict[str, Any]:
    """Load default training settings from YAML configuration."""
    if not _YAML_AVAILABLE or not train_config_path.is_file():
        return {}
    with train_config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return raw if isinstance(raw, dict) else {}


def main(argv: list[str] | None = None) -> int:
    """Run VideoMAE fine-tuning training pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        dataset_config = DatasetConfig.load(args.config)
        train_defaults = load_train_settings(args.train_config)

        epochs = args.epochs or train_defaults.get("epochs", 10)
        batch_size = args.batch_size or train_defaults.get("batch_size", 4)
        learning_rate = args.lr or train_defaults.get("learning_rate", 5e-5)
        freeze_backbone = (
            args.freeze_backbone
            if args.freeze_backbone is not None
            else train_defaults.get("freeze_backbone", True)
        )
        unfreeze_epoch = args.unfreeze_epoch or train_defaults.get("unfreeze_epoch")
        checkpoint_dir = args.checkpoint_dir or train_defaults.get("checkpoint_dir", "checkpoints")
        log_dir = args.log_dir or train_defaults.get("log_dir", "logs")
        model_name = train_defaults.get("pretrained_model_name", "MCG-NJU/videomae-base")

        device_str = args.device
        if device_str == "auto":
            try:
                import torch
                device_str = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device_str = "cpu"

        LOGGER.info("Loading preprocessed training dataset...")
        try:
            train_dataset = AURAVideoDataset(
                dataset_config.processed_dir, split="train", config=dataset_config
            )
        except DatasetLoadError as error:
            LOGGER.error("Cannot initialize training dataset: %s", error)
            return 2

        if len(train_dataset) == 0:
            LOGGER.error(
                "Training dataset has 0 preprocessed clips. "
                "Run 'python scripts/prepare_dataset.py process' first."
            )
            return 2

        # Validation dataset (optional)
        val_dataset = None
        try:
            val_dataset = AURAVideoDataset(
                dataset_config.processed_dir, split="val", config=dataset_config
            )
            if len(val_dataset) == 0:
                val_dataset = None
        except DatasetLoadError:
            val_dataset = None

        try:
            train_loader = create_dataloader(
                train_dataset, batch_size=batch_size, shuffle=True
            )
            val_loader = (
                create_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
                if val_dataset is not None
                else None
            )
        except RuntimeError as error:
            LOGGER.error("Failed to create DataLoader: %s", error)
            return 2

        LOGGER.info("Initializing VideoMAE classifier (%s)...", model_name)
        model = AURAVideoMAEClassifier(
            num_classes=train_dataset.num_classes,
            id2label=train_dataset.id_to_label,
            label2id=train_dataset.label_to_id,
            pretrained_model_name_or_path=model_name,
            freeze_backbone=freeze_backbone,
        )

        start_epoch = 1
        if args.resume and args.resume.is_file():
            LOGGER.info("Resuming training from checkpoint: %s", args.resume)
            manager = CheckpointManager(checkpoint_dir)
            checkpoint = manager.load_checkpoint(args.resume, model, device=device_str)
            start_epoch = checkpoint.get("epoch", 0) + 1
            LOGGER.info("Resuming at epoch %d", start_epoch)

        trainer = Trainer(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            epochs=epochs,
            device=device_str,
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            unfreeze_epoch=unfreeze_epoch,
        )

        summary = trainer.fit(start_epoch=start_epoch)
        print("\n--- Training Complete ---")
        print(f"Best Validation Loss: {summary['best_val_loss']:.4f}")
        return 0

    except (ConfigurationError, ModelError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
