from __future__ import annotations

from PIL import Image
import pytest

from aura.inference import InferenceEngine, PredictionResult, read_frame_folder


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


def test_video_webm_annotation_and_upload_frame_limit(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    class DummyModel:
        def eval(self):
            pass

        def __call__(self, pixel_values):
            return {"logits": torch.tensor([[1.0, 0.0]])}

    source = tmp_path / "source.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 8, (64, 64))
    assert writer.isOpened()
    try:
        for _ in range(4):
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    finally:
        writer.release()
    engine = InferenceEngine(model=DummyModel(), clip_length=4, image_size=16)
    output = tmp_path / "annotated.webm"
    engine.process_video(source, output, max_frames=4)
    capture = cv2.VideoCapture(str(output))
    try:
        count = 0
        while capture.read()[0]:
            count += 1
        assert count == 4
    finally:
        capture.release()
    with pytest.raises(ValueError, match="demo limit"):
        engine.process_video(source, max_frames=3)
    with pytest.raises(ValueError, match="resolution"):
        engine.process_video(source, max_pixels=63 * 64)


def test_frame_folder_uses_numeric_order(tmp_path) -> None:
    for n in (10, 2, 1):
        Image.new("RGB", (8, 8), (n, 0, 0)).save(tmp_path / f"frame{n}.PNG")
    (tmp_path / "frame3.png").mkdir()
    images = read_frame_folder(tmp_path, 3)
    assert [frame.getpixel((0, 0))[0] for frame in images] == [1, 2, 10]


def fake_capture(monkeypatch, count, reported):
    import cv2
    import numpy as np

    class Capture:
        index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return {cv2.CAP_PROP_FRAME_COUNT: reported, cv2.CAP_PROP_FPS: 16}.get(prop, 64)

        def read(self):
            self.index += 1
            if self.index > count:
                return False, None
            return True, np.full((64, 64, 3), self.index, dtype=np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _: Capture())


@pytest.mark.parametrize(("count", "stride", "ends"), [
    (3, 4, [3]), (16, 4, [16]), (19, 4, [16, 19]),
    (34, 10, [16, 26, 34]), (36, 10, [16, 26, 36]), (43, 21, [16, 37, 43]),
])
def test_video_scores_last_frame_even_when_length_unknown(tmp_path, monkeypatch, count, stride, ends):
    fake_capture(monkeypatch, count, reported=0)
    source = tmp_path / "source.mp4"
    source.touch()
    engine = InferenceEngine(None)
    windows, annotations = [], []

    def score(frames):
        indices = [int(frame[0, 0, 0]) for frame in frames]
        windows.append(indices)
        return PredictionResult(indices[-1], "test", 1.0, {})

    def draw(frame, prediction, fps):
        annotations.append((int(frame[0, 0, 0]), prediction.class_id))
        return frame

    monkeypatch.setattr(engine, "predict_clip", score)
    monkeypatch.setattr(engine, "_draw_annotation", draw)
    out = tmp_path / "annotated.mp4"
    engine.process_video(source, out, stride=stride)
    assert windows == [list(range(max(1, end - 15), end + 1)) for end in ends]
    assert [idx for idx, _ in annotations] == list(range(1, count + 1))
    assert engine.last_prediction.class_id == annotations[-1][1] == count
    assert out.stat().st_size > 0


def test_truncated_video_clears_prediction_and_preserves_output(tmp_path, monkeypatch):
    from aura.state import InferenceState

    fake_capture(monkeypatch, 17, reported=35)
    engine = InferenceEngine(None)
    source, output = tmp_path / "source.mp4", tmp_path / "annotation.mp4"
    source.touch()
    output.write_bytes(b"previous annotation")

    def score(frames):
        engine.last_prediction = PredictionResult(0, "test", 1.0, {})
        return engine.last_prediction

    monkeypatch.setattr(engine, "predict_clip", score)
    with pytest.raises(ValueError, match="decoded 17 of 35"):
        engine.process_video(source, output)
    assert engine.last_prediction is None
    assert engine.state == InferenceState.ERROR
    assert output.read_bytes() == b"previous annotation"
    assert set(tmp_path.iterdir()) == {source, output}
