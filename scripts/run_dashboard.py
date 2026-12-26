"""CLI entry point for running the AURA Web Dashboard and monitoring server."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.web.app import run_dashboard_server

LOGGER = logging.getLogger(__name__)


def default_checkpoint(root: Path) -> Path | None:
    """Prefer the documented run, then the evaluated research checkpoint."""
    for run in ("clean-seed42", "holdout", "holdout-seed42-retry"):
        candidate = root / "checkpoints" / run / "best.pt"
        if candidate.is_file():
            return candidate
    return None


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for running the web dashboard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Validation-selected checkpoint. Prefers clean-seed42/best.pt over legacy runs.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "dataset.yaml",
        help="Path to dataset configuration YAML.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Local loopback address (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port number (default: 8000).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device (default: auto).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")
    parser.add_argument("--metrics", type=Path, help="Matching held-out metrics.json.")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads (default: 4).")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Launch the Web Dashboard server."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive.")
        if args.checkpoint is not None and not args.checkpoint.is_file():
            raise ValueError(f"Checkpoint does not exist: {args.checkpoint}")
        if not args.config.is_file():
            raise ValueError(f"Dataset configuration does not exist: {args.config}")
        checkpoint = args.checkpoint or default_checkpoint(PROJECT_ROOT)
        if checkpoint is None:
            LOGGER.warning("No checkpoint found. Only the research report is available.")
        import torch

        torch.set_num_threads(args.threads)
        run_dashboard_server(
            host=args.host,
            port=args.port,
            checkpoint_path=checkpoint,
            config_path=args.config,
            device=args.device,
            metrics_path=args.metrics,
        )
        return 0
    except Exception as error:
        LOGGER.error("Dashboard server error: %s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
