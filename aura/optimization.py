"""Model optimization module for AURA: ONNX format export, INT8 quantization, and ONNX Runtime inference."""

from __future__ import annotations

from inspect import signature
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from PIL import Image

from aura.state import OptimizationState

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


if _TORCH_AVAILABLE:
    class _LogitsOnly(torch.nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.model = model

        def forward(self, pixel_values: Any) -> Any:
            output = self.model(pixel_values)
            return output if isinstance(output, torch.Tensor) else output["logits"]


def verify_logits(reference: np.ndarray, candidate: np.ndarray, *,
                  quantized: bool = False) -> dict[str, float]:
    """Validate numeric output and class agreement for paired CPU predictions."""
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if (reference.ndim != 2 or reference.size == 0 or reference.shape != candidate.shape
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise OptimizationError("PyTorch and ONNX must produce matching finite logits arrays.")
    error = float(np.max(np.abs(candidate - reference)))
    agreement = float(np.mean(np.argmax(candidate, axis=1) == np.argmax(reference, axis=1)))
    probabilities = []
    for logits in (reference, candidate):
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities.append(exp / exp.sum(axis=1, keepdims=True))
    drift = float(np.max(np.abs(probabilities[0] - probabilities[1])))
    if quantized:
        if agreement < 0.95 or drift > 0.08:
            raise OptimizationError(
                f"Quantized parity failed: top-1 agreement {agreement:.1%}, probability drift {drift:.4f}."
            )
    elif agreement < 1 or not np.allclose(reference, candidate, atol=1e-4, rtol=1e-3):
        raise OptimizationError(
            f"ONNX parity failed: top-1 agreement {agreement:.1%}, max logit error {error:.6g}."
        )
    return {"top1_agreement": agreement, "max_logit_error": error, "max_probability_drift": drift}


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

    pytorch_model = _LogitsOnly(model).to(device).eval()

    # Dummy input matching VideoMAE clip tensor shape (B=1, T=16, C=3, H=224, W=224)
    dummy_input = torch.randn(1, clip_length, 3, image_size, image_size, device=device)

    dynamic_axes = {
        "pixel_values": {0: "batch_size"},
        "logits": {0: "batch_size"},
    }

    try:
        LOGGER.info("[%s] Exporting PyTorch model to ONNX format (opset %d)...", OptimizationState.EXPORTING_ONNX.value, opset_version)
        exporter_options = (
            {"dynamo": False} if "dynamo" in signature(torch.onnx.export).parameters else {}
        )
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
            **exporter_options,
        )
        LOGGER.info("[%s] Successfully exported ONNX model to: %s", OptimizationState.ONNX_EXPORTED.value, out_file)
        return out_file
    except Exception as error:
        LOGGER.error("[%s] ONNX export failed: %s", OptimizationState.FAILED.value, error)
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
        LOGGER.info("[%s] Applying INT8 dynamic quantization to ONNX graph...", OptimizationState.QUANTIZING_INT8.value)
        quantize_dynamic(
            model_input=str(in_file),
            model_output=str(out_file),
            weight_type=QuantType.QUInt8,
            per_channel=True,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        LOGGER.info("[%s] Successfully saved INT8 quantized ONNX model to: %s", OptimizationState.QUANTIZED.value, out_file)
        return out_file
    except Exception as error:
        LOGGER.error("[%s] ONNX quantization failed: %s", OptimizationState.FAILED.value, error)
        raise OptimizationError(f"ONNX quantization failed: {error}") from error


class ONNXInferenceSession:
    """Lightweight inference engine running ONNX models via ONNX Runtime."""

    def __init__(self, onnx_model_path: str | Path, id2label: dict[int, str] | None = None,
                 *, threads: int | None = None) -> None:
        if not _ONNXRUNTIME_AVAILABLE:
            raise OptimizationError("onnxruntime is required to run ONNXInferenceSession.")

        self.model_path = Path(onnx_model_path).resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model file does not exist: {self.model_path}")

        options = ort.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.id2label = id2label or {}

    def run_logits(self, pixel_values: np.ndarray) -> np.ndarray:
        """Return model logits for every clip in a normalized float32 array."""
        if not _NUMPY_AVAILABLE:
            raise RuntimeError("NumPy is required for ONNX model prediction.")

        if pixel_values.ndim == 4:
            pixel_values = np.expand_dims(pixel_values, axis=0)
        inputs = {self.input_name: pixel_values.astype(np.float32, copy=False)}
        return self.session.run([self.output_name], inputs)[0]

    def predict(self, pixel_values: np.ndarray) -> dict[str, Any]:
        """Return the first clip's prediction and runtime in milliseconds."""
        t0 = time.time()
        logits = self.run_logits(pixel_values)[0]
        duration = time.time() - t0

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
