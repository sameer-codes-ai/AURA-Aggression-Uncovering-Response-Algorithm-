"""CLI entry point for evaluating VideoMAE video aggression classification models."""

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
from aura.dataset import AURAVideoDataset, DatasetLoadError, create_dataloader
from aura.evaluation import Evaluator, save_evaluation_report
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.provenance import validate_input
from aura.splits import MANIFEST_NAME, split_fingerprint, split_fingerprint_matches
from aura.training import CheckpointManager

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for model evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
        help="Path to dataset configuration YAML.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint file (.pt).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory to save evaluation reports and plots.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="DataLoader batch size.")
    parser.add_argument("--manifest", type=Path, help="Same split manifest used for training.")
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
    """Run model evaluation pipeline."""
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

        LOGGER.info("Loading preprocessed '%s' dataset split...", args.split)
        try:
            dataset = AURAVideoDataset(
                dataset_config.processed_dir, split=args.split, config=dataset_config,
                manifest_path=args.manifest,
            )
        except DatasetLoadError as error:
            LOGGER.error("Cannot load dataset split '%s': %s", args.split, error)
            return 2

        if len(dataset) == 0:
            LOGGER.error("Dataset split '%s' contains 0 clips.", args.split)
            return 2

        dataloader = create_dataloader(dataset, batch_size=args.batch_size, shuffle=False)

        LOGGER.info("Initializing model architecture...")
        model = AURAVideoMAEClassifier(
            num_classes=dataset.num_classes,
            id2label=dataset.id_to_label,
            label2id=dataset.label_to_id,
        )

        LOGGER.info("Loading checkpoint: %s", args.checkpoint)
        checkpoint_manager = CheckpointManager(args.checkpoint.parent)
        checkpoint = checkpoint_manager.load_checkpoint(args.checkpoint, model, device="cpu")
        validate_input(model, dataset_config)
        root = dataset_config.processed_dir
        fingerprint = split_fingerprint(root, args.manifest)
        manifest = args.manifest or root / MANIFEST_NAME
        training_data = (checkpoint.get("config") or {}).get("trainer") or {}
        matched_split = (
            split_fingerprint_matches(root, training_data.get("dataset_fingerprint"), args.manifest)
            and json.loads(manifest.read_text(encoding="utf-8"))["version"] == 2
        )
        if args.split != "train" and not matched_split:
            LOGGER.warning("Unverified, legacy or different split. Treat metrics as exploratory.")

        LOGGER.info("Evaluating model performance on %d samples...", len(dataset))
        target_names = [dataset.id_to_label[i] for i in sorted(dataset.id_to_label.keys())]
        evaluator = Evaluator(
            model=model,
            dataloader=dataloader,
            device=device_str,
            target_names=target_names,
        )

        metrics = evaluator.evaluate()
        metrics.split = args.split
        metrics.checkpoint = str(args.checkpoint)
        metrics.checkpoint_split_match = matched_split
        metrics.checkpoint_sha256 = checkpoint["checkpoint_sha256"]
        metrics.checkpoint_epoch = checkpoint["epoch"]
        metrics.dataset_fingerprint = fingerprint

        saved_files = save_evaluation_report(metrics, args.output_dir, target_names=target_names)
        (args.output_dir / "predictions.json").write_text(
            json.dumps({"split": args.split, "checkpoint": str(args.checkpoint),
                        "checkpoint_split_match": matched_split,
                        "checkpoint_sha256": metrics.checkpoint_sha256,
                        "checkpoint_epoch": metrics.checkpoint_epoch,
                        "dataset_fingerprint": fingerprint,
                        "clip_ids": [sample.clip_id for sample in dataset.samples],
                        "target_names": target_names, "y_true": evaluator.targets,
                        "y_probs": evaluator.probabilities}) + "\n",
            encoding="utf-8",
        )

        print("\n================ EVALUATION SUMMARY ================")
        print(f"Split:               {args.split}")
        print(f"Total Samples:       {metrics.total_samples}")
        print(f"Accuracy:            {metrics.accuracy:.4f}")
        print(f"Precision (Macro):   {metrics.precision_macro:.4f}")
        print(f"Recall (Macro):      {metrics.recall_macro:.4f}")
        print(f"F1 Score (Macro):    {metrics.f1_macro:.4f}")
        if metrics.roc_auc_macro is not None:
            print(f"ROC-AUC (Macro):     {metrics.roc_auc_macro:.4f}")
        print("\nClassification Report:")
        print(metrics.classification_report_text)
        print("====================================================")
        print(f"Saved artifacts to: {args.output_dir}")
        return 0

    except (ConfigurationError, ModelError, OSError, RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
