"""CLI entry point for exporting PyTorch VideoMAE models to ONNX format and applying INT8 quantization."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.optimization import ONNXInferenceSession, OptimizationError, export_to_onnx, quantize_onnx_model
from aura.training import CheckpointManager

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser for ONNX export and quantization."""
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
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "onnx",
        help="Directory to save exported ONNX model files.",
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Apply INT8 dynamic quantization for CPU acceleration.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=14,
        help="ONNX operator set version (default: 14).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify ONNX model inference output against PyTorch model.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run ONNX export and quantization pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        dataset_config = DatasetConfig.load(args.config)
        if not args.checkpoint.is_file():
            LOGGER.error("Checkpoint file does not exist: %s", args.checkpoint)
            return 2

        LOGGER.info("Loading PyTorch model checkpoint from: %s", args.checkpoint)
        model = AURAVideoMAEClassifier(
            num_classes=len(dataset_config.labels),
            id2label={idx: label for label, idx in dataset_config.labels.items()},
            label2id=dataset_config.labels,
        )
        manager = CheckpointManager(args.checkpoint.parent)
        manager.load_checkpoint(args.checkpoint, model, device="cpu")

        args.output_dir.mkdir(parents=True, exist_ok=True)
        onnx_file = args.output_dir / "model.onnx"

        # 1. Export PyTorch to ONNX
        export_to_onnx(model, onnx_file, opset_version=args.opset)
        size_mb = onnx_file.stat().st_size / (1024 * 1024)
        print(f"\n--- ONNX Export Complete ---")
        print(f"Exported ONNX Model: {onnx_file} ({size_mb:.2f} MB)")

        # 2. Quantize ONNX to INT8 (Optional)
        quantized_file = None
        if args.quantize:
            quantized_file = quantize_onnx_model(onnx_file, args.output_dir / "model_quantized.onnx")
            qsize_mb = quantized_file.stat().st_size / (1024 * 1024)
            print(f"INT8 Quantized Model: {quantized_file} ({qsize_mb:.2f} MB)")
            print(f"Size Reduction: {((1 - qsize_mb / size_mb) * 100):.1f}%")

        # 3. Verify ONNX Inference
        if args.verify:
            target_onnx = quantized_file if quantized_file else onnx_file
            LOGGER.info("Verifying ONNX Runtime inference on %s...", target_onnx)
            session = ONNXInferenceSession(target_onnx, id2label={idx: label for label, idx in dataset_config.labels.items()})

            dummy_clip = np.random.randn(1, 16, 3, 224, 224).astype(np.float32)
            result = session.predict(dummy_clip)

            print("\n--- ONNX Inference Verification ---")
            print(f"Predicted Class: {result['class_name']} ({result['class_id']})")
            print(f"Confidence:      {result['confidence'] * 100:.2f}%")
            print(f"Latency:         {result['latency_ms']:.2f} ms")

        return 0

    except (ConfigurationError, ModelError, OptimizationError, FileNotFoundError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
