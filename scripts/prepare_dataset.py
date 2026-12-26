"""CLI for inspecting, organising, and preprocessing AURA datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import sys

# Supports the documented `python scripts/prepare_dataset.py ...` invocation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.dataset import AURAVideoDataset, DatasetLoadError, create_dataloader
from aura.dataset_sources import DatasetLayoutError, inspect_sources, iter_all_samples, organize_ucf_frames
from aura.preprocessing import process_samples
from aura.splits import MANIFEST_NAME, build_manifest, write_manifest

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
        help="Path to the dataset YAML configuration.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Print raw-dataset statistics.")
    _add_source_filter(inspect_parser)
    inspect_parser.add_argument("--json", action="store_true", help="Emit JSON instead of a table.")

    organize_parser = subparsers.add_parser(
        "organize", help="Copy UCF mixed frames into separate per-video folders."
    )
    organize_parser.add_argument("--source", default="ucf_crime", help="Configured UCF source name.")
    organize_parser.add_argument("--overwrite", action="store_true", help="Replace existing organised clips.")

    process_parser = subparsers.add_parser("process", help="Generate uniformly sampled processed clips.")
    _add_source_filter(process_parser)
    process_parser.add_argument("--workers", type=int, default=1, help="I/O worker threads (default: 1).")
    process_parser.add_argument("--overwrite", action="store_true", help="Replace existing processed clips.")
    process_parser.add_argument("--dry-run", action="store_true", help="List planned clips without writing files.")

    split_parser = subparsers.add_parser("split", help="Partition processed clips by source video.")
    split_parser.add_argument("--seed", type=int, default=42)
    split_parser.add_argument("--val-fraction", type=float, default=0.15)
    split_parser.add_argument("--test-fraction", type=float, default=0.15)
    split_parser.add_argument("--dry-run", action="store_true")
    split_parser.add_argument("--overwrite", action="store_true")
    split_parser.add_argument("--clean", action="store_true",
                              help="Validate, deduplicate and quarantine conflicting clips (default).")
    split_parser.add_argument("--manifest", type=Path,
                              help="New JSON manifest path (default: processed/splits.json).")

    verify_parser = subparsers.add_parser("verify-loader", help="Validate loading processed clips with AURAVideoDataset.")
    verify_parser.add_argument("--split", default="train", help="Dataset split to verify (default: train).")
    verify_parser.add_argument("--batch-size", type=int, default=4, help="DataLoader batch size (default: 4).")
    verify_parser.add_argument("--manifest", type=Path, help="Split manifest to verify.")
    return parser


def _add_source_filter(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", dest="sources", action="append", help="Source name to include; repeat as needed."
    )


def main(argv: list[str] | None = None) -> int:
    """Run the selected dataset-preparation command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        config = DatasetConfig.load(args.config)
        if args.command == "inspect":
            return _inspect(config, args.sources, args.json)
        if args.command == "organize":
            summary = organize_ucf_frames(config, args.source, overwrite=args.overwrite)
            print(
                f"Organised {summary.videos_written} video(s), skipped {summary.videos_skipped}; "
                f"copied {summary.frames_written} frame(s) to {summary.output_dir}"
            )
            return 0
        if args.command == "process":
            summary = process_samples(
                config,
                iter_all_samples(config, args.sources),
                workers=args.workers,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            print(
                f"Processed clips: written={summary.written}, skipped={summary.skipped}, "
                f"failed={summary.failed}"
            )
            if args.dry_run:
                for result in summary.results:
                    print(f"PLAN  {result.output_path}")
            return 1 if summary.failed else 0
        if args.command == "split":
            target = args.manifest or config.processed_dir / MANIFEST_NAME
            if target.suffix.casefold() != ".json" or target.name.casefold() == "metadata.json":
                raise ValueError("Choose a JSON manifest path other than a clip metadata file.")
            settings = dict(seed=args.seed, val_fraction=args.val_fraction,
                            test_fraction=args.test_fraction)
            if not args.dry_run and not args.overwrite and target.exists():
                raise ValueError("Split manifest already exists. Choose another --manifest or use --overwrite.")
            print("Verifying processed clips and checking for identical frames...", flush=True)
            manifest = build_manifest(config, **settings)
            for name, paths in manifest["splits"].items():
                print(f"{name}: {len(paths)} clips")
            reasons = Counter(item["reason"] for item in manifest["excluded"].values())
            for reason, count in sorted(reasons.items()):
                print(f"Excluded ({reason}): {count} clips")
            if not args.dry_run:
                write_manifest(target, manifest, overwrite=args.overwrite)
                print(f"Saved verified split assignments to {target}")
            return 0
        if args.command == "verify-loader":
            return _verify_loader(config, args.split, args.batch_size, args.manifest)
    except (ConfigurationError, DatasetLayoutError, OSError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2
    raise AssertionError(f"Unhandled command: {args.command}")


def _inspect(config: DatasetConfig, sources: list[str] | None, as_json: bool) -> int:
    reports = inspect_sources(config, sources)
    if as_json:
        print(
            json.dumps(
                [
                    {
                        "source": report.source_name,
                        "type": report.source_type,
                        "path": str(report.path),
                        "exists": report.exists,
                        "videos": report.videos,
                        "frames": report.frames,
                        "labels": report.labels,
                    }
                    for report in reports
                ],
                indent=2,
            )
        )
        return 0
    print(f"{'Source':20} {'Exists':6} {'Videos':>8} {'Frames':>8} Labels")
    for report in reports:
        label_text = ", ".join(f"{label}={count}" for label, count in report.labels.items()) or "-"
        print(
            f"{report.source_name:20} {str(report.exists):6} {report.videos:8d} "
            f"{report.frames:8d} {label_text}"
        )
    return 0


def _verify_loader(
    config: DatasetConfig, split: str, batch_size: int, manifest_path: Path | None = None,
) -> int:
    try:
        kwargs = {"manifest_path": manifest_path} if manifest_path is not None else {}
        dataset = AURAVideoDataset(config.processed_dir, split=split, config=config, **kwargs)
    except DatasetLoadError as error:
        LOGGER.error("Failed to load dataset split %r: %s", split, error)
        return 2

    print(f"Loaded {len(dataset)} preprocessed clip(s) for split '{split}'.")
    print(f"Classes ({dataset.num_classes}): {dataset.label_to_id}")
    print(f"Class distribution: {dataset.class_counts}")

    if len(dataset) == 0:
        LOGGER.error("Dataset has 0 clips. Process the dataset before verifying.")
        return 2

    try:
        first = dataset[0]
        shape = getattr(first["pixel_values"], "shape", type(first["pixel_values"]))
        print(f"Sample 0 clip_id: {first['clip_id']}")
        print(f"Sample 0 label: {first['label_name']} ({first['label']})")
        print(f"Sample 0 pixel_values shape: {shape}")
        dataloader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)
        batch = next(iter(dataloader))
        batch_shape = getattr(batch["pixel_values"], "shape", type(batch["pixel_values"]))
        print(f"First DataLoader batch pixel_values shape: {batch_shape}")
        print(f"First DataLoader batch labels: {batch['labels']}")
    except (RuntimeError, ValueError, OSError, StopIteration) as error:
        LOGGER.error("Failed to verify DataLoader: %s", error)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
