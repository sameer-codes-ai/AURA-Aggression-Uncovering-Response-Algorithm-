from __future__ import annotations

from PIL import Image
import pytest

from aura.inference import InferenceEngine, PredictionResult


def test_prediction_result_dataclass() -> None:
    res = PredictionResult(class_id=1, class_name="Violence", confidence=0.95, probabilities={"Violence": 0.95, "Normal": 0.05})
    assert res.class_id == 1
    assert res.class_name == "Violence"
    assert res.confidence == 0.95
    assert res.probabilities["Violence"] == 0.95


def test_inference_engine_initialization() -> None:
    class DummyModel:
        def eval(self) -> None:
            pass

    engine = InferenceEngine(model=DummyModel(), clip_length=16, image_size=224)
    assert engine.clip_length == 16
    assert engine.image_size == 224


def test_predict_clip_with_pil_images() -> None:
    class DummyModel:
        def eval(self) -> None:
            pass

        def _default_tensor_transform(self, images: list[Image.Image]) -> list[Image.Image]:
            return images

        def __call__(self, pixel_values: float) -> dict[str, float]:
            return {}

    engine = InferenceEngine(model=DummyModel(), clip_length=4)
    frames = [Image.new("RGB", (10, 10), (200, 0, 0)) for _ in range(4)]
    result = engine.predict_clip(frames)
    assert isinstance(result, PredictionResult)
