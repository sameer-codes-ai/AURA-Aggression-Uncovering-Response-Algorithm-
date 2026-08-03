from __future__ import annotations

from pathlib import Path

import pytest

from aura.optimization import ONNXInferenceSession, OptimizationError, export_to_onnx, quantize_onnx_model


def test_optimization_error_class() -> None:
    err = OptimizationError("Test optimization error")
    assert str(err) == "Test optimization error"


def test_onnx_inference_session_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "non_existent.onnx"
    with pytest.raises((FileNotFoundError, OptimizationError)):
        ONNXInferenceSession(missing_path)


def test_quantize_onnx_model_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "missing.onnx"
    with pytest.raises((FileNotFoundError, OptimizationError)):
        quantize_onnx_model(missing_path)
