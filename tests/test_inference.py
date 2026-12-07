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
    torch = pytest.importorskip("torch")

    class DummyModel:
        def eval(self) -> None:
            pass

        def __call__(self, pixel_values):
            assert pixel_values.shape == (1, 4, 3, 10, 10)
            return {"logits": torch.tensor([[0.0, 2.0]])}

    engine = InferenceEngine(model=DummyModel(), clip_length=4, image_size=10)
    frames = [Image.new("RGB", (10, 10), (200, 0, 0)) for _ in range(4)]
    result = engine.predict_clip(frames)
    assert isinstance(result, PredictionResult)
    assert result.class_id == 1
    assert engine.get_state_snapshot()["total_inferences"] == 1
