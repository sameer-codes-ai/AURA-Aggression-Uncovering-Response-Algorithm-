"""Model optimization module for AURA: ONNX format export, INT8 quantization, and ONNX Runtime inference."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Sequence

from PIL import Image

LOGGER = logging.getLogger(__name__)

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    import onnxruntime as ort
    _ONNXRUNTIME_AVAILABLE = True
except ImportError:
    _ONNXRUNTIME_AVAILABLE = False

try:
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    _ONNX_QUANT_AVAILABLE = True
except ImportError:
    _ONNX_QUANT_AVAILABLE = False


class OptimizationError(RuntimeError):
    """Raised when ONNX graph export or quantization fails."""


def export_to_onnx(
    model: Any,
    output_path: str | Path,
    clip_length: int = 16,
    image_size: int = 224,
    opset_version: int = 14,
    device: str = "cpu",
) -> Path:
    """Export PyTorch VideoMAE classifier model to ONNX format.

    Args:
        model: AURAVideoMAEClassifier or PyTorch Module.
        output_path: Target path for the generated .onnx file.
        clip_length: Number of video frames per clip (default: 16).
        image_size: Spatial frame resolution (default: 224).
        opset_version: ONNX operator set version (default: 14).
        device: Compute device ('cpu' or 'cuda').

    Returns:
        Path to exported .onnx model file.
    """
    if not _TORCH_AVAILABLE:
        raise OptimizationError("PyTorch ('torch') is required for ONNX export.")

    out_file = Path(output_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pytorch_model = getattr(model, "model", model)
    if hasattr(pytorch_model, "eval"):
        pytorch_model.eval()

    # Dummy input matching VideoMAE clip tensor shape (B=1, T=16, C=3, H=224, W=224)
    dummy_input = torch.randn(1, clip_length, 3, image_size, image_size, device=device)

    dynamic_axes = {
        "pixel_values": {0: "batch_size"},
        "logits": {0: "batch_size"},
    }

    try:
        LOGGER.info("Exporting PyTorch model to ONNX format (opset %d)...", opset_version)
        torch.onnx.export(
            pytorch_model,
            (dummy_input,),
            str(out_file),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
        )
        LOGGER.info("Successfully exported ONNX model to: %s", out_file)
        return out_file
    except Exception as error:
        raise OptimizationError(f"ONNX export failed: {error}") from error


def quantize_onnx_model(
    onnx_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Apply INT8 dynamic quantization to an ONNX model file for CPU acceleration."""
    if not _ONNX_QUANT_AVAILABLE:
        raise OptimizationError(
            "onnx or onnxruntime quantization modules are not installed. "
            "Please run: pip install onnx onnxruntime"
        )

    in_file = Path(onnx_path).resolve()
    if not in_file.is_file():
        raise FileNotFoundError(f"Input ONNX model file does not exist: {in_file}")

    if output_path is None:
        out_file = in_file.with_name(f"{in_file.stem}_quantized.onnx")
    else:
        out_file = Path(output_path).resolve()

    out_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        LOGGER.info("Applying INT8 dynamic quantization to ONNX graph...")
        quantize_dynamic(
            model_input=str(in_file),
            model_output=str(out_file),
            weight_type=QuantType.QUInt8,
        )
        LOGGER.info("Successfully saved INT8 quantized ONNX model to: %s", out_file)
        return out_file
    except Exception as error:
        raise OptimizationError(f"ONNX quantization failed: {error}") from error


class ONNXInferenceSession:
    """Lightweight inference engine running ONNX models via ONNX Runtime."""

    def __init__(self, onnx_model_path: str | Path, id2label: dict[int, str] | None = None) -> None:
        if not _ONNXRUNTIME_AVAILABLE:
            raise OptimizationError("onnxruntime is required to run ONNXInferenceSession.")

        self.model_path = Path(onnx_model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file does not exist: {self.model_path}")

        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.id2label = id2label or {}

    def predict(self, pixel_values: np.ndarray) -> dict[str, Any]:
        """Run ONNX model inference on a numpy float32 clip array (B, T, C, H, W)."""
        if not _NUMPY_AVAILABLE:
            raise RuntimeError("NumPy is required for ONNX model prediction.")

        if pixel_values.ndim == 4:
            pixel_values = np.expand_dims(pixel_values, axis=0)

        t0 = time.time()
        outputs = self.session.run([self.output_name], {self.input_name: pixel_values.astype(np.float32)})
        duration = time.time() - t0

        logits = outputs[0][0]  # First sample in batch
        exp_logits = np.exp(logits - np.max(logits))
        probs = exp_logits / np.sum(exp_logits)

        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])
        class_name = self.id2label.get(class_id, f"Class_{class_id}")

        return {
            "class_id": class_id,
            "class_name": class_name,
            "confidence": confidence,
            "probabilities": {self.id2label.get(i, f"Class_{i}"): float(p) for i, p in enumerate(probs)},
            "latency_ms": duration * 1000.0,
        }
