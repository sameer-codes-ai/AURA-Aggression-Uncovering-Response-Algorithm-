"""CLI for inspecting, organising, and preprocessing AURA datasets."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

# Supports the documented `python scripts/prepare_dataset.py ...` invocation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.dataset_sources import DatasetLayoutError, inspect_sources, iter_all_samples, organize_ucf_frames
from aura.preprocessing import process_samples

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
    except (ConfigurationError, DatasetLayoutError, ValueError) as error:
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


if __name__ == "__main__":
    raise SystemExit(main())