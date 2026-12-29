"""CLI entry point for fine-tuning VideoMAE models for AURA video aggression classification."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any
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
from aura.provenance import validate_input
from aura.splits import MANIFEST_NAME, split_fingerprint, split_fingerprint_matches
from aura.training import Trainer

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
    parser.add_argument("--manifest", type=Path, help="Path to the verified split manifest.")
    parser.add_argument(
        "--early-stopping", action=argparse.BooleanOptionalAction, default=None,
        help="Allow validation stagnation to end training before the epoch target; "
             "use --no-early-stopping to train through the requested epoch.",
    )
    parser.add_argument(
        "--early-stopping-patience", type=int, default=None,
        help="Consecutive plateau epochs allowed when early stopping is enabled.",
    )
    parser.add_argument("--seed", type=int, default=42, help="PyTorch training seed.")
    parser.add_argument("--threads", type=int, help="Limit PyTorch CPU threads.")
    parser.add_argument(
        "--no-validation", action="store_true", help="Explicitly run without a validation split."
    )
    parser.add_argument("--batch-size", type=int, default=None, help="DataLoader batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        default=None,
        help="Freeze VideoMAE backbone parameters.",
    )
    parser.add_argument(
        "--cache-features", type=Path, nargs="?", const=Path("outputs/videomae-features"),
        metavar="DIR",
        help="Cache frozen train/validation features on disk (default: outputs/videomae-features). "
             "Extract one clip at a time, then use --batch-size for the head.",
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
        help="Resume from latest.pt or pending-validation.pt after an interrupted validation.",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device (default: auto).")
    parser.add_argument(
        "--loss-type",
        type=str,
        default=None,
        choices=["weighted_ce", "focal", "ce"],
        help="Loss function type for handling class imbalance (default: from train.yaml).",
    )
    parser.add_argument(
        "--balanced-sampling",
        action="store_true",
        default=None,
        help="Enable WeightedRandomSampler for uniform batch representation across classes.",
    )
    parser.add_argument(
        "--no-balanced-sampling",
        dest="balanced_sampling",
        action="store_false",
        help="Disable WeightedRandomSampler.",
    )
    parser.add_argument(
        "--class-weights",
        type=str,
        default=None,
        choices=["auto", "none"],
        help="Class weight mode ('auto' computes inverse frequency, 'none' disables weighting).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=None,
        help="Label smoothing factor (e.g. 0.05).",
    )
    parser.add_argument(
        "--monitor-metric",
        type=str,
        default=None,
        choices=["val_f1", "val_loss", "val_acc"],
        help="Metric to monitor for early stopping and best checkpoint selection (default: val_f1).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")
    return parser


def load_train_settings(train_config_path: Path) -> dict[str, Any]:
    """Load default training settings from YAML configuration."""
    if not _YAML_AVAILABLE or not train_config_path.is_file():
        raise ValueError(f"Cannot load training settings from {train_config_path}.")
    with train_config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError("Training configuration must be a YAML mapping.")
    return raw


def check_run_paths(checkpoints: Path, logs: Path, resume: Path | None) -> None:
    """Refuse accidental overwrites before opening writers or loading a model."""
    if resume is not None:
        if resume.resolve().parent != checkpoints.resolve():
            raise ValueError("--checkpoint-dir must match the resume checkpoint directory.")
        return
    if any(checkpoints.glob("*.pt")) or (logs / "history.json").exists():
        raise ValueError("Existing run detected. Use new checkpoint and log directories or --resume.")


def legacy_resume_defaults(saved: dict[str, Any], defaults: dict[str, Any], lr: float | None) -> float:
    """Keep historical runs numerically compatible across repeated resumes."""
    groups = (saved.get("optimizer_state_dict") or {}).get("param_groups", [])
    stored_lr = groups[0]["lr"] if groups else defaults.get("learning_rate", 5e-5)
    if lr is not None and lr != stored_lr:
        raise ValueError("Cannot override the legacy optimizer learning rate when resuming.")
    if groups:
        defaults["weight_decay"] = groups[0].get("weight_decay", 0.01)
    defaults.update(dropout_rate=0.0, max_grad_norm=None, gradient_accumulation_steps=1, save_top_k=1)
    return stored_lr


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
        if args.resume is not None and not args.resume.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        import torch

        torch.manual_seed(args.seed)
        if args.threads is not None:
            if args.threads < 1:
                raise ValueError("--threads must be positive.")
            torch.set_num_threads(args.threads)

        epochs = args.epochs if args.epochs is not None else train_defaults.get("epochs", 10)
        batch_size = args.batch_size if args.batch_size is not None else train_defaults.get("batch_size", 4)
        learning_rate = args.lr if args.lr is not None else train_defaults.get("learning_rate", 5e-5)
        if epochs < 1 or batch_size < 1 or learning_rate <= 0:
            raise ValueError("Epochs, batch size, and learning rate must be positive.")
        freeze_backbone = (
            args.freeze_backbone
            if args.freeze_backbone is not None
            else train_defaults.get("freeze_backbone", True)
        )
        unfreeze_epoch = (args.unfreeze_epoch if args.unfreeze_epoch is not None
                          else train_defaults.get("unfreeze_epoch"))
        if unfreeze_epoch is not None and unfreeze_epoch < 1:
            raise ValueError("--unfreeze-epoch must be positive.")
        if args.cache_features is not None and (not freeze_backbone or unfreeze_epoch is not None):
            raise ValueError("--cache-features requires a frozen backbone without --unfreeze-epoch.")
        checkpoint_dir = args.checkpoint_dir or (
            args.resume.parent if args.resume else Path(train_defaults.get("checkpoint_dir", "checkpoints"))
        )
        log_dir = args.log_dir or Path(train_defaults.get("log_dir", "logs"))
        check_run_paths(checkpoint_dir, log_dir, args.resume)
        manifest = args.manifest or dataset_config.processed_dir / MANIFEST_NAME
        fingerprint = split_fingerprint(dataset_config.processed_dir, args.manifest)
        if (args.resume is None or args.cache_features is not None) and (
            not fingerprint or json.loads(manifest.read_text(encoding="utf-8"))["version"] != 2
        ):
            raise ValueError("Fresh training and feature caching require a clean v2 split. "
                             "Run prepare_dataset.py split "
                             "--clean --manifest <new.json> and pass that file with --manifest.")
        legacy = False
        if args.resume:
            # Inspect on the meta device without retaining another copy of the full model.
            saved = torch.load(args.resume, map_location="meta", weights_only=True)
            state = (saved.get("config") or {}).get("trainer") or {}
            saved_id = state.get("dataset_fingerprint")
            if saved_id and split_fingerprint_matches(dataset_config.processed_dir, saved_id, args.manifest):
                fingerprint = saved_id
            elif saved_id or fingerprint:
                raise ValueError("Resume requires the original split manifest.")
            legacy = "experiment" not in state or state["experiment"].get("legacy", False)
            if legacy and any(option is None for option in (
                args.batch_size, args.loss_type, args.class_weights, args.balanced_sampling
            )):
                raise ValueError("Legacy resume: specify the original --batch-size, --loss-type, "
                                 "--class-weights and --[no-]balanced-sampling settings.")
            if legacy:
                LOGGER.warning("Legacy resume: preserving zero classifier dropout and no gradient clipping.")
                learning_rate = legacy_resume_defaults(saved, train_defaults, args.lr)
            del saved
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
                dataset_config.processed_dir, split="train", config=dataset_config,
                manifest_path=args.manifest,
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

        val_dataset = None
        if not args.no_validation:
            try:
                val_dataset = AURAVideoDataset(
                    dataset_config.processed_dir, split="val", config=dataset_config,
                    manifest_path=args.manifest,
                )
                if not len(val_dataset):
                    raise DatasetLoadError("Validation split is empty.")
            except DatasetLoadError as error:
                LOGGER.error("%s Run 'python scripts/prepare_dataset.py split' first.", error)
                return 2

        loss_type = args.loss_type or train_defaults.get("loss_type", "weighted_ce")
        balanced_sampling = (
            args.balanced_sampling
            if args.balanced_sampling is not None
            else train_defaults.get("balanced_sampling", True)
        )
        class_weights_mode = args.class_weights or train_defaults.get("class_weights", "auto")
        label_smoothing = (
            args.label_smoothing
            if args.label_smoothing is not None
            else train_defaults.get("label_smoothing", 0.05)
        )
        focal_gamma = float(train_defaults.get("focal_gamma", 2.0))
        monitor_metric = args.monitor_metric or train_defaults.get("monitor_metric", "val_f1")
        early_stopping_enabled = (
            args.early_stopping if args.early_stopping is not None
            else train_defaults.get("early_stopping_enabled", False)
        )
        early_stopping_patience = (
            args.early_stopping_patience if args.early_stopping_patience is not None
            else train_defaults.get("early_stopping_patience", 3)
        )
        if not isinstance(early_stopping_patience, int) or early_stopping_patience < 1:
            raise ValueError("Early stopping patience must be a positive integer.")

        # Compute balanced class weights from dataset if enabled
        class_weights = None
        if class_weights_mode == "auto":
            class_weights = train_dataset.compute_class_weights(method="balanced", smoothing=0.1)
            LOGGER.info(
                "Computed inverse-frequency class weights: %s",
                {train_dataset.id_to_label[i]: round(w, 2) for i, w in enumerate(class_weights)},
            )

        try:
            train_loader = create_dataloader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                balanced_sampling=balanced_sampling,
            )
            val_loader = (
                create_dataloader(val_dataset, batch_size=batch_size, shuffle=False)
                if val_dataset is not None
                else None
            )
        except RuntimeError as error:
            LOGGER.error("Failed to create DataLoader: %s", error)
            return 2

        LOGGER.info("Initializing VideoMAE classifier (%s, loss=%s)...", model_name, loss_type)
        model = AURAVideoMAEClassifier(
            num_classes=train_dataset.num_classes,
            id2label=train_dataset.id_to_label,
            label2id=train_dataset.label_to_id,
            pretrained_model_name_or_path=model_name,
            freeze_backbone=freeze_backbone,
            dropout_rate=float(train_defaults.get("dropout_rate", 0.1)),
            class_weights=class_weights,
            loss_type=loss_type,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

        validate_input(model, dataset_config)
        trainer = Trainer(
            model=model,
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=train_defaults.get("weight_decay", 0.01),
            gradient_accumulation_steps=train_defaults.get("gradient_accumulation_steps", 1),
            max_grad_norm=train_defaults.get("max_grad_norm"),
            save_top_k=train_defaults.get("save_top_k", 1),
            device=device_str,
            checkpoint_dir=checkpoint_dir,
            log_dir=log_dir,
            early_stopping_patience=early_stopping_patience,
            early_stopping_enabled=early_stopping_enabled,
            early_stopping_min_delta=train_defaults.get("early_stopping_min_delta", 0.001),
            unfreeze_epoch=unfreeze_epoch,
            monitor_metric=monitor_metric,
            dataset_fingerprint=fingerprint,
            experiment={"pretrained_model": model_name, "seed": args.seed, "legacy": legacy,
                        "class_weights_mode": class_weights_mode, "balanced_sampling": balanced_sampling},
        )

        try:
            start_epoch = trainer.resume(args.resume) if args.resume else 1
        except Exception:
            if trainer.writer is not None:
                trainer.writer.close()
            raise
        summary = trainer.fit(start_epoch=start_epoch, feature_cache_dir=args.cache_features)
        history_path = Path(log_dir) / "history.json"
        history_path.parent.mkdir(parents=True, exist_ok=True)
        history_path.write_text(json.dumps(summary["history"], indent=2) + "\n", encoding="utf-8")
        if trainer.early_stopping.should_stop:
            print(f"\n--- Training stopped early at epoch {summary['history'][-1]['epoch']} of {epochs} ---")
        else:
            print(f"\n--- Training Complete: epoch {epochs} reached ---")
        if summary["best_val_loss"] is not None:
            print(f"Selected checkpoint validation loss: {summary['best_val_loss']:.4f}")
        else:
            print(f"Best training loss: {summary['best_train_loss']:.4f}")
        print(f"Saved epoch metrics to: {history_path}")
        return 0

    except (ConfigurationError, ImportError, ModelError, OSError, RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
