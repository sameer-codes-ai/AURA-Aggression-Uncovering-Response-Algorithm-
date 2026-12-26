"""CLI entry point for exporting PyTorch VideoMAE models to ONNX format and applying INT8 quantization."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from statistics import median
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aura.config import ConfigurationError, DatasetConfig
from aura.dataset import AURAVideoDataset, DatasetLoadError
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.optimization import (
    ONNXInferenceSession, OptimizationError, export_to_onnx, quantize_onnx_model, verify_logits,
)
from aura.training import CheckpointManager
from aura.provenance import validate_input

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
    parser.add_argument("--verify-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--manifest", type=Path, help="Path to the verification split manifest.")
    parser.add_argument("--verify-samples", type=int, default=12)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for both runtimes.")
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
        if args.threads < 1 or args.verify_samples < 1:
            raise ValueError("Thread and verification sample counts must be positive.")
        dataset = None
        if args.verify:
            dataset = AURAVideoDataset(dataset_config.processed_dir, split=args.verify_split,
                                       config=dataset_config, manifest_path=args.manifest)
            if not len(dataset):
                raise ValueError("The verification split has no processed clips.")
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
        validate_input(model, dataset_config)
        manager.load_checkpoint(args.checkpoint, model, device="cpu")
        import torch

        torch.set_num_threads(args.threads)

        args.output_dir.mkdir(parents=True, exist_ok=True)
        onnx_file = args.output_dir / "model.onnx"

        # 1. Export PyTorch to ONNX
        export_to_onnx(model, onnx_file, clip_length=dataset_config.clip_length,
                       image_size=dataset_config.image_size, opset_version=args.opset)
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
        if dataset is not None:
            files = {"float": onnx_file}
            if quantized_file is not None:
                files["int8"] = quantized_file
            sessions = {name: ONNXInferenceSession(path, threads=args.threads)
                        for name, path in files.items()}
            indices = np.linspace(0, len(dataset) - 1, min(args.verify_samples, len(dataset)), dtype=int)
            reference, outputs = [], {name: [] for name in files}
            times = {name: [] for name in ("pytorch", *files)}
            model.eval()
            with torch.inference_mode():
                warmup = dataset[int(indices[0])]["pixel_values"].unsqueeze(0)
                model(warmup)
                for session in sessions.values():
                    session.run_logits(warmup.numpy())
                for index in indices:
                    clip = dataset[int(index)]["pixel_values"].unsqueeze(0)
                    start = time.perf_counter()
                    reference.append(model(clip)["logits"].numpy())
                    times["pytorch"].append((time.perf_counter() - start) * 1000)
                    for name, session in sessions.items():
                        start = time.perf_counter()
                        outputs[name].append(session.run_logits(clip.numpy()))
                        times[name].append((time.perf_counter() - start) * 1000)
            results = {}
            expected = np.concatenate(reference)
            for name, logits in outputs.items():
                try:
                    results[name] = {"passed": True, **verify_logits(
                        expected, np.concatenate(logits), quantized=name == "int8",
                    )}
                except OptimizationError as error:
                    results[name] = {"passed": False, "error": str(error)}
            report = {"checkpoint": str(args.checkpoint), "split": args.verify_split,
                      "clips": len(indices), "threads": args.threads, "parity": results,
                      "median_latency_ms": {name: median(values) for name, values in times.items()}}
            report_path = args.output_dir / "verification.json"
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2))
            if any(not result["passed"] for result in results.values()):
                return 2

        return 0

    except (ConfigurationError, DatasetLoadError, ImportError, ModelError, OSError, RuntimeError, ValueError) as error:
        LOGGER.error("%s", error)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
