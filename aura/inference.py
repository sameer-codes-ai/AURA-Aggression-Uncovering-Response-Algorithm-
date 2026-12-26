"""Real-time sliding window clip inference, video annotation, and webcam stream processing for AURA."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Sequence
from uuid import uuid4

from PIL import Image

from aura.config import DatasetConfig
from aura.dataset import IMAGENET_MEAN, IMAGENET_STD
from aura.dataset_sources import IMAGE_EXTENSIONS, _path_key
from aura.preprocessing import uniform_indices
from aura.provenance import validate_input
from aura.state import InferenceState, InferenceStateMachine

LOGGER = logging.getLogger(__name__)

try:
    import cv2
    _OPENCV_AVAILABLE = True
except ImportError:
    _OPENCV_AVAILABLE = False

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    import torch
    import torch.nn.functional as F
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

try:
    from tqdm import tqdm
    _TQDM_AVAILABLE = True
except ImportError:  # pragma: no cover
    _TQDM_AVAILABLE = False


def read_frame_folder(directory: Path, clip_length: int) -> list[Image.Image]:
    """Read frames in the same numeric filename order as dataset preparation."""
    paths = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.casefold() in IMAGE_EXTENSIONS),
        key=_path_key,
    )
    if not paths:
        raise ValueError(f"Frame directory is empty: {directory}")
    frames = []
    for index in uniform_indices(len(paths), clip_length):
        with Image.open(paths[index]) as image:
            frames.append(image.convert("RGB"))
    return frames


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Output prediction for a single video clip."""

    class_id: int
    class_name: str
    confidence: float
    probabilities: dict[str, float]


class InferenceEngine:
    """Sliding-window video clip inference engine."""

    def __init__(
        self,
        model: Any,
        config: DatasetConfig | None = None,
        device: str = "cpu",
        clip_length: int | None = None,
        image_size: int | None = None,
    ) -> None:
        self.model = model
        self.config = config
        if config is not None:
            validate_input(model, config)
        self.device = torch.device(device) if _TORCH_AVAILABLE else "cpu"
        self.clip_length = clip_length if clip_length is not None else (config.clip_length if config else 16)
        self.image_size = image_size if image_size is not None else (config.image_size if config else 224)
        if self.clip_length < 1 or self.image_size < 1:
            raise ValueError("Clip length and image size must be positive.")
        self.last_prediction: PredictionResult | None = None
        self.state_machine = InferenceStateMachine(clip_length=self.clip_length)

        if hasattr(self.model, "eval"):
            self.model.eval()
        if _TORCH_AVAILABLE and hasattr(self.model, "to"):
            self.model.to(self.device)

        # Label mappings
        if hasattr(model, "model") and hasattr(model.model, "config"):
            self.id2label = getattr(model.model.config, "id2label", {})
        else:
            self.id2label = {}

    @property
    def state(self) -> InferenceState:
        """Return the current lifecycle state of the inference engine."""
        return self.state_machine.current_state

    def get_state_snapshot(self) -> dict[str, Any]:
        """Return a structured state snapshot for DX, AX, and UI telemetry."""
        return self.state_machine.get_snapshot()

    def prepare_clip(self, frames: Sequence[Image.Image | np.ndarray]) -> Any:
        """Sample frames and return a normalized (B, T, C, H, W) tensor on the model device."""
        if len(frames) == 0:
            raise ValueError("Frames list cannot be empty.")
        if not _TORCH_AVAILABLE or not _NUMPY_AVAILABLE:
            raise RuntimeError("PyTorch and NumPy are required for clip inference.")
        pil_images: list[Image.Image] = []
        for index in uniform_indices(len(frames), self.clip_length):
            frame = frames[index]
            if isinstance(frame, np.ndarray):
                if frame.ndim == 3 and frame.shape[2] == 3:
                    pil_images.append(Image.fromarray(frame[:, :, ::-1]))
                else:
                    pil_images.append(Image.fromarray(frame).convert("RGB"))
            elif isinstance(frame, Image.Image):
                pil_images.append(frame.convert("RGB"))
            else:
                raise TypeError(f"Unsupported frame type: {type(frame)}")

        if hasattr(self.model, "_default_tensor_transform"):
            pixel_values = self.model._default_tensor_transform(pil_images)
        else:
            size = (self.image_size, self.image_size)
            arrays = [np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
                      for img in pil_images]
            normalized = (np.stack(arrays) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            pixel_values = torch.from_numpy(normalized.transpose(0, 3, 1, 2))
        if not isinstance(pixel_values, torch.Tensor):
            raise TypeError("Clip transform must return a PyTorch tensor.")
        if pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(0)
        return pixel_values.to(self.device)

    def predict_clip(self, frames: Sequence[Image.Image | np.ndarray]) -> PredictionResult:
        """Run a model forward pass on a uniformly sampled clip."""
        start = time.perf_counter()
        pixel_values = self.prepare_clip(frames)
        if self.state == InferenceState.ERROR:
            self.state_machine.update_buffer_count(0)
        self.state_machine.update_buffer_count(self.clip_length)
        self.state_machine.start_inference()
        try:
            with torch.inference_mode():
                probs = F.softmax(self.model(pixel_values=pixel_values)["logits"], dim=-1)[0]
                confidence, predicted = probs.max(dim=-1)
                class_id = int(predicted.item())
                probabilities = {
                    self.id2label.get(i, f"Class_{i}"): value for i, value in enumerate(probs.tolist())
                }
                result = PredictionResult(
                    class_id, self.id2label.get(class_id, f"Class_{class_id}"),
                    float(confidence.item()), probabilities,
                )
        except Exception as error:
            self.state_machine.fail(str(error))
            raise
        self.last_prediction = result
        self.state_machine.finish_inference(latency=time.perf_counter() - start)
        return result

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        stride: int = 4,
        *,
        max_frames: int | None = None,
        max_pixels: int | None = None,
    ) -> Path | None:
        """Process a video file with a sliding window, drawing annotations and FPS."""
        if not _OPENCV_AVAILABLE:
            raise RuntimeError("opencv-python is required for video file processing.")
        if stride < 1:
            raise ValueError("Video stride must be at least one.")

        vpath = Path(video_path).resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file does not exist: {vpath}")
        out_file = Path(output_path).resolve() if output_path is not None else None
        if out_file == vpath:
            raise ValueError("Annotated output must differ from the input video.")
        self.last_prediction = None

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            if max_frames is not None:
                raise ValueError("Cannot decode this video. Try another file or codec.")
            raise RuntimeError(f"Could not open video file: {vpath}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        partial = None
        try:
            if max_pixels is not None and not 0 < width * height <= max_pixels:
                raise ValueError("Use a video with a resolution of up to 1920 × 1080 pixels.")
            if out_file is not None:
                partial = out_file.with_name(f".{out_file.stem}.{uuid4().hex}{out_file.suffix}")
                writer = _open_video_writer(partial, fps_video, (width, height))
        except Exception:
            cap.release()
            if partial is not None:
                partial.unlink(missing_ok=True)
            raise

        buffer: deque[np.ndarray] = deque(maxlen=self.clip_length)
        frame_idx = 0
        current_pred = PredictionResult(0, f"Buffering (0/{self.clip_length})", 0.0, {})

        t_start = time.perf_counter()
        pending = 0

        def score_window() -> PredictionResult:
            # Only publish new frames. For a short clip or a partial final stride,
            # hold them until EOF so the annotation agrees with last_prediction.
            prediction = self.predict_clip(list(buffer))
            if writer is not None:
                fps = frame_idx / max(1e-5, time.perf_counter() - t_start)
                for raw in list(buffer)[-pending:]:
                    writer.write(self._draw_annotation(raw, prediction, fps))
            return prediction

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = (
            tqdm(total=total_frames, desc=f"Processing {vpath.name}", unit="frame")
            if _TQDM_AVAILABLE and total_frames > 0
            else None
        )

        try:
            if max_frames is not None and total_frames > max_frames:
                raise ValueError(f"Video exceeds the demo limit of {max_frames} frames.")
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                if max_frames is not None and frame_idx >= max_frames:
                    raise ValueError(f"Video exceeds the demo limit of {max_frames} frames.")
                if max_pixels is not None and frame.shape[:2] != (height, width):
                    raise ValueError("Video dimensions must remain constant.")

                # For a stride longer than the window, frames between windows
                # retain the previous prediction without growing the buffer.
                if pending == self.clip_length:
                    if writer is not None:
                        fps = frame_idx / max(1e-5, time.perf_counter() - t_start)
                        writer.write(self._draw_annotation(buffer[0], current_pred, fps))
                    pending -= 1
                buffer.append(frame.copy())
                pending += 1
                frame_idx += 1
                self.state_machine.update_buffer_count(len(buffer))

                if len(buffer) == self.clip_length and (frame_idx - self.clip_length) % stride == 0:
                    current_pred = score_window()
                    pending = 0
                elif len(buffer) < self.clip_length:
                    current_pred = PredictionResult(0, f"Buffering ({len(buffer)}/{self.clip_length})", 0.0, {})

                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(pred=current_pred.class_name, conf=f"{current_pred.confidence * 100:.1f}%")

            if not buffer:
                if max_frames is not None:
                    raise ValueError("Video has no readable frames.")
                raise RuntimeError(f"Video has no readable frames: {vpath}")
            if frame_idx < total_frames:
                raise ValueError(
                    f"Incomplete video: decoded {frame_idx} of {total_frames} reported frames. "
                    "Check the source or re-encode the video."
                )
            if pending:
                current_pred = score_window()
            if writer is not None and partial is not None and out_file is not None:
                writer.release()
                writer = None
                partial.replace(out_file)
        except Exception as error:
            self.last_prediction = None
            self.state_machine.fail(str(error))
            raise
        finally:
            if pbar is not None:
                pbar.close()
            cap.release()
            if writer is not None:
                writer.release()
            if partial is not None:
                partial.unlink(missing_ok=True)
            if self.state != InferenceState.ERROR:
                self.state_machine.stop()

        self.last_prediction = current_pred
        LOGGER.info("Processed %d frames from video: %s", frame_idx, vpath)
        return out_file

    def process_webcam(
        self,
        camera_index: int = 0,
        output_path: str | Path | None = None,
        stride: int = 4,
    ) -> None:
        """Run real-time video aggression inference on a live webcam feed."""
        if not _OPENCV_AVAILABLE:
            raise RuntimeError("opencv-python is required for webcam processing.")
        if stride < 1:
            raise ValueError("Webcam stride must be at least one.")

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera stream at index {camera_index}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_cam = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        try:
            if output_path is not None:
                writer = _open_video_writer(Path(output_path).resolve(), fps_cam, (width, height))
        except Exception:
            cap.release()
            raise

        buffer: deque[np.ndarray] = deque(maxlen=self.clip_length)
        frame_idx = 0
        start = time.perf_counter()
        current_pred = PredictionResult(0, f"Buffering (0/{self.clip_length})", 0.0, {})

        print(f"Started webcam stream on camera {camera_index}. Press 'q' to quit.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                buffer.append(frame.copy())
                frame_idx += 1
                self.state_machine.update_buffer_count(len(buffer))

                if len(buffer) == self.clip_length and (frame_idx - self.clip_length) % stride == 0:
                    current_pred = self.predict_clip(list(buffer))
                elif len(buffer) < self.clip_length:
                    current_pred = PredictionResult(0, f"Buffering ({len(buffer)}/{self.clip_length})", 0.0, {})
                fps = frame_idx / max(1e-5, time.perf_counter() - start)

                annotated = self._draw_annotation(frame, current_pred, fps)

                if writer is not None:
                    writer.write(annotated)

                cv2.imshow("AURA Real-Time Aggression Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()
            self.state_machine.stop()

    def _draw_annotation(self, frame: np.ndarray, pred: PredictionResult, fps: float) -> np.ndarray:
        """Overlay prediction label, confidence, and FPS text onto an OpenCV BGR frame."""
        canvas = frame.copy()
        h, w, _ = canvas.shape

        # Select color based on threat level and state
        name_lower = pred.class_name.lower()
        if "buffering" in name_lower or "initializing" in name_lower:
            color = (255, 180, 0)  # Amber for buffering / priming state
            text_label = f"AURA: {pred.class_name.upper()}"
        else:
            is_normal = name_lower in {"normal", "nonviolence", "nonviolent"}
            color = (0, 220, 0) if is_normal else (0, 0, 220)  # Green for normal, Red for anomaly/violence
            text_label = f"AURA: {pred.class_name.upper()} ({pred.confidence * 100:.1f}%)"

        # Fit two separate lines to the available image dimensions.
        margin = max(3, min(15, w // 40, h // 20))
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_fps = f"Processing FPS: {fps:.1f}"
        longest = max(cv2.getTextSize(text, font, 1.0, 1)[0][0]
                      for text in (text_label, text_fps))
        scale = max(0.1, min(0.85, (w - 2 * margin) / max(1, longest),
                             h / 180.0))
        thickness = 1 if scale < 0.65 else 2
        (_, text_height), baseline = cv2.getTextSize(text_label, font, scale, thickness)
        line_height = text_height + baseline + margin
        header_height = min(h, 2 * line_height + margin)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, header_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)

        cv2.putText(canvas, text_label, (margin, margin + text_height), font,
                    scale, color, thickness, cv2.LINE_AA)
        cv2.putText(canvas, text_fps, (margin, margin + text_height + line_height), font,
                    scale, (255, 255, 255), thickness, cv2.LINE_AA)

        return canvas


def _open_video_writer(path: Path, fps: float, size: tuple[int, int]) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    codec = "VP80" if path.suffix.lower() == ".webm" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Could not open annotated video output: {path}")
    return writer
