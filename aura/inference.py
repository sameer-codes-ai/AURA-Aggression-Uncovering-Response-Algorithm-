"""Real-time sliding window clip inference, video annotation, and webcam stream processing for AURA."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Sequence

from PIL import Image

from aura.config import DatasetConfig
from aura.dataset import AURAVideoDataset
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.training import CheckpointManager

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
        clip_length: int = 16,
        image_size: int = 224,
    ) -> None:
        self.model = model
        self.config = config
        self.device = torch.device(device) if _TORCH_AVAILABLE else "cpu"
        self.clip_length = clip_length
        self.image_size = image_size

        if hasattr(self.model, "eval"):
            self.model.eval()
        if _TORCH_AVAILABLE and hasattr(self.model, "to"):
            self.model.to(self.device)

        # Label mappings
        if hasattr(model, "model") and hasattr(model.model, "config"):
            self.id2label = getattr(model.model.config, "id2label", {})
        else:
            self.id2label = {}

    def predict_clip(self, frames: Sequence[Image.Image | np.ndarray]) -> PredictionResult:
        """Run model inference on a 16-frame clip sequence."""
        if len(frames) == 0:
            raise ValueError("Frames list cannot be empty.")

        # Convert all frames to PIL RGB Images
        pil_images: list[Image.Image] = []
        for frame in frames:
            if _NUMPY_AVAILABLE and isinstance(frame, np.ndarray):
                if frame.ndim == 3 and frame.shape[2] == 3:
                    # Expect BGR from OpenCV, convert to RGB
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if _OPENCV_AVAILABLE else frame
                    pil_images.append(Image.fromarray(rgb))
                else:
                    pil_images.append(Image.fromarray(frame))
            elif isinstance(frame, Image.Image):
                pil_images.append(frame.convert("RGB"))
            else:
                raise TypeError(f"Unsupported frame type: {type(frame)}")

        # Uniformly sample clip_length frames if needed
        if len(pil_images) != self.clip_length:
            indices = np.linspace(0, len(pil_images) - 1, num=self.clip_length, dtype=np.int64) if _NUMPY_AVAILABLE else list(range(min(len(pil_images), self.clip_length)))
            pil_images = [pil_images[idx] for idx in indices]

        # Process frames into tensor
        if hasattr(self.model, "_default_tensor_transform"):
            pixel_values = self.model._default_tensor_transform(pil_images)
        else:
            # Fallback tensor creation
            frames_arr = [np.array(img.resize((self.image_size, self.image_size)), dtype=np.float32) / 255.0 for img in pil_images] if _NUMPY_AVAILABLE else []
            stacked = np.stack(frames_arr, axis=0) if _NUMPY_AVAILABLE else None
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32) if _NUMPY_AVAILABLE else None
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32) if _NUMPY_AVAILABLE else None
            norm = (stacked - mean) / std if _NUMPY_AVAILABLE else stacked
            trans = np.transpose(norm, (0, 3, 1, 2)) if _NUMPY_AVAILABLE else norm
            pixel_values = torch.from_numpy(trans).float() if _TORCH_AVAILABLE and _NUMPY_AVAILABLE else trans

        if _TORCH_AVAILABLE and isinstance(pixel_values, torch.Tensor):
            if pixel_values.ndim == 4:
                pixel_values = pixel_values.unsqueeze(0)  # Shape: (1, T, C, H, W)
            pixel_values = pixel_values.to(self.device)

            with torch.no_grad():
                outputs = self.model(pixel_values=pixel_values)
                logits = outputs["logits"]
                probs = F.softmax(logits, dim=-1)[0]
                conf, pred_id = torch.max(probs, dim=-1)
                class_id = int(pred_id.item())
                confidence = float(conf.item())
                probs_list = probs.cpu().tolist()

            class_name = self.id2label.get(class_id, f"Class_{class_id}")
            prob_dict = {
                self.id2label.get(idx, f"Class_{idx}"): float(p)
                for idx, p in enumerate(probs_list)
            }
            return PredictionResult(class_id, class_name, confidence, prob_dict)

        # Mock result if torch is unavailable
        return PredictionResult(0, "Normal", 1.0, {"Normal": 1.0})

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        stride: int = 4,
    ) -> Path | None:
        """Process a video file with a sliding window, drawing annotations and FPS."""
        if not _OPENCV_AVAILABLE:
            raise RuntimeError("opencv-python is required for video file processing.")

        vpath = Path(video_path).resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file does not exist: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {vpath}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        out_file = None
        if output_path is not None:
            out_file = Path(output_path).resolve()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, fps_video, (width, height))

        buffer: deque[np.ndarray] = deque(maxlen=self.clip_length)
        frame_idx = 0
        current_pred = PredictionResult(0, "Initializing...", 0.0, {})

        t_start = time.time()
        processed_count = 0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pbar = (
            tqdm(total=total_frames, desc=f"Processing {vpath.name}", unit="frame")
            if _TQDM_AVAILABLE and total_frames > 0
            else None
        )

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                buffer.append(frame.copy())
                frame_idx += 1

                if len(buffer) == self.clip_length and (frame_idx % stride == 0 or frame_idx == self.clip_length):
                    t0 = time.time()
                    current_pred = self.predict_clip(list(buffer))
                    t1 = time.time()
                    fps_calc = 1.0 / max(1e-5, (t1 - t0))
                else:
                    fps_calc = processed_count / max(1e-5, (time.time() - t_start))

                annotated = self._draw_annotation(frame, current_pred, fps_calc)
                processed_count += 1

                if writer is not None:
                    writer.write(annotated)

                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix(pred=current_pred.class_name, conf=f"{current_pred.confidence * 100:.1f}%")

        finally:
            if pbar is not None:
                pbar.close()
            cap.release()
            if writer is not None:
                writer.release()

        LOGGER.info("Processed %d frames from video: %s", processed_count, vpath)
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

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera stream at index {camera_index}")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_cam = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        if output_path is not None:
            out_file = Path(output_path).resolve()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, fps_cam, (width, height))

        buffer: deque[np.ndarray] = deque(maxlen=self.clip_length)
        frame_idx = 0
        current_pred = PredictionResult(0, "Initializing...", 0.0, {})

        print(f"Started webcam stream on camera {camera_index}. Press 'q' to quit.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                buffer.append(frame.copy())
                frame_idx += 1

                t0 = time.time()
                if len(buffer) == self.clip_length and frame_idx % stride == 0:
                    current_pred = self.predict_clip(list(buffer))
                t1 = time.time()
                fps = 1.0 / max(1e-5, (t1 - t0))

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

    def _draw_annotation(self, frame: np.ndarray, pred: PredictionResult, fps: float) -> np.ndarray:
        """Overlay prediction label, confidence, and FPS text onto an OpenCV BGR frame."""
        canvas = frame.copy()
        h, w, _ = canvas.shape

        # Select color based on threat level
        is_normal = pred.class_name.lower() in {"normal", "nonviolence", "nonviolent"}
        color = (0, 220, 0) if is_normal else (0, 0, 220)  # Green for normal, Red for anomaly/violence

        # Draw semi-transparent header overlay
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)

        # Draw Label and Confidence
        text_label = f"AURA: {pred.class_name.upper()} ({pred.confidence * 100:.1f}%)"
        cv2.putText(canvas, text_label, (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)

        # Draw FPS counter
        text_fps = f"FPS: {fps:.1f}"
        cv2.putText(canvas, text_fps, (w - 140, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        return canvas
