"""Web application server for AURA real-time dashboard and REST API."""

from __future__ import annotations

import base64
from dataclasses import asdict
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler
from io import BytesIO
from ipaddress import IPv4Address
import json
import logging
from pathlib import Path
import socketserver
from threading import Lock
import time
from typing import Any
from uuid import uuid4

from PIL import Image

from aura.config import DatasetConfig
from aura.inference import InferenceEngine
from aura.model import AURAVideoMAEClassifier
from aura.state import ServerStateMachine, VideoUploadState
from aura.training import CheckpointManager

LOGGER = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_VIDEO_BYTES = 64 * 1024 * 1024
MAX_CLIP_BYTES = 2 * 1024 * 1024
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


class RequestError(ValueError):
    """An invalid request with an HTTP response code."""

    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


class AURADashboardHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler for AURA Web Dashboard and REST APIs."""

    checkpoint_path: Path | None = None
    dataset_config: DatasetConfig | None = None
    inference_engine: InferenceEngine | None = None
    device: str = "cpu"
    server_state_machine: ServerStateMachine = ServerStateMachine()
    inference_lock = Lock()
    timeout = 30

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def do_GET(self) -> None:
        """Handle HTTP GET requests for static files and REST APIs."""
        url_path = self.path.split("?")[0]

        if url_path == "/":
            self.path = "/index.html"
            return super().do_GET()

        if url_path == "/api/status":
            engine_snapshot = self.inference_engine.get_state_snapshot() if self.inference_engine else None
            self._send_json({
                "status": "online",
                "server_state": self.server_state_machine.current_state.value,
                "model_loaded": self.inference_engine is not None,
                "clip_length": self.inference_engine.clip_length if self.inference_engine else None,
                "image_size": self.inference_engine.image_size if self.inference_engine else None,
                "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
                "device": self.device,
                "labels": list(self.dataset_config.labels.keys()) if self.dataset_config else [],
                "server": self.server_state_machine.get_snapshot(),
                "inference_engine": engine_snapshot,
            })
            return

        if url_path == "/api/state":
            engine_snapshot = self.inference_engine.get_state_snapshot() if self.inference_engine else None
            self._send_json({
                "server": self.server_state_machine.get_snapshot(),
                "inference_engine": engine_snapshot,
                "model_loaded": self.inference_engine is not None,
                "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
                "device": self.device,
                "active_requests": self.server_state_machine.active_requests,
                "labels": list(self.dataset_config.labels.keys()) if self.dataset_config else [],
            })
            return

        if url_path == "/api/metrics":
            for candidate in [
                Path("outputs/holdout/metrics.json").resolve(),
                Path("outputs/metrics.json").resolve(),
                Path("outputs/eval_results/metrics.json").resolve(),
            ]:
                if candidate.is_file():
                    try:
                        data = json.loads(candidate.read_text(encoding="utf-8"))
                        if not data.get("split"):
                            continue
                        report_txt = candidate.parent / "classification_report.txt"
                        if "classification_report_text" not in data and report_txt.is_file():
                            data["classification_report_text"] = report_txt.read_text(encoding="utf-8")
                        self._send_json(data)
                        return
                    except Exception as err:
                        LOGGER.warning("Error reading metrics file %s: %s", candidate, err)
            self._send_json({"message": "No evaluation report with split information is available. Run scripts/evaluate.py on a held-out split."})
            return

        if url_path.startswith("/outputs/"):
            file_path = Path(self.path.lstrip("/")).resolve()
            if file_path.is_file() and file_path.is_relative_to(Path.cwd() / "outputs"):
                self.directory = str(Path.cwd())
                return super().do_GET()

        return super().do_GET()

    def do_POST(self) -> None:
        """Handle HTTP POST requests for video inference and predictions."""
        if self.path not in {"/api/predict/video", "/api/predict/clip"}:
            self._send_json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)
            return
        engine = self.inference_engine
        if engine is None:
            self._send_json({"error": "Model is unavailable."}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            return
        if not self.inference_lock.acquire(blocking=False):
            self._send_json({"error": "Model is busy."}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            return

        self.server_state_machine.start_request()
        try:
            if self.path == "/api/predict/video":
                response = self._predict_video(engine)
            else:
                response = self._predict_browser_clip(engine)
            self._send_json(response)
        except RequestError as error:
            self._send_json({"error": str(error), "upload_state": VideoUploadState.FAILED.value},
                            status=error.status)
        except Exception:
            LOGGER.exception("Error processing prediction request")
            self._send_json({"error": "Prediction failed.", "upload_state": VideoUploadState.FAILED.value},
                            status=HTTPStatus.INTERNAL_SERVER_ERROR)
        finally:
            self.server_state_machine.end_request()
            self.inference_lock.release()

    def _predict_video(self, engine: InferenceEngine) -> dict[str, Any]:
        filename, video_bytes = self._parse_multipart_video(self.headers.get("Content-Type", ""))
        suffix = Path(filename).suffix.lower()
        if suffix not in VIDEO_SUFFIXES:
            raise RequestError("Unsupported video extension.")
        temp_dir = Path("outputs/web_uploads").resolve()
        temp_dir.mkdir(parents=True, exist_ok=True)
        upload_id = uuid4().hex
        source = temp_dir / f"{upload_id}{suffix}"
        output = temp_dir / f"annotated_{upload_id}.mp4"
        try:
            source.write_bytes(video_bytes)
            engine.process_video(source, output_path=output)
            prediction = engine.last_prediction
            if prediction is None:
                raise RuntimeError("Inference returned no video prediction.")
        except Exception:
            output.unlink(missing_ok=True)
            raise
        finally:
            source.unlink(missing_ok=True)
        return {"filename": filename, "status": "processed",
                "upload_state": VideoUploadState.COMPLETED.value,
                "annotated_video_url": f"/outputs/web_uploads/{output.name}",
                **asdict(prediction)}

    def _predict_browser_clip(self, engine: InferenceEngine) -> dict[str, Any]:
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip() != "application/json":
            raise RequestError("Content-Type must be application/json.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        try:
            payload = json.loads(self._read_body(MAX_CLIP_BYTES))
        except (UnicodeError, json.JSONDecodeError) as error:
            raise RequestError("Invalid clip JSON.") from error
        frames = payload.get("frames") if isinstance(payload, dict) else None
        if not isinstance(frames, list) or len(frames) != engine.clip_length:
            raise RequestError(f"Expected {engine.clip_length} JPEG frames.")
        images = []
        for frame in frames:
            try:
                data = base64.b64decode(frame, validate=True)
                with Image.open(BytesIO(data), formats=["JPEG"]) as image:
                    if image.size != (engine.image_size, engine.image_size):
                        raise RequestError(f"Frames must be {engine.image_size} pixels square.")
                    images.append(image.convert("RGB"))
            except (ValueError, TypeError, OSError, Image.DecompressionBombError) as error:
                if isinstance(error, RequestError):
                    raise
                raise RequestError("Invalid JPEG frame.") from error
        start = time.perf_counter()
        prediction = engine.predict_clip(images)
        return {**asdict(prediction), "latency_ms": (time.perf_counter() - start) * 1000}

    def _read_body(self, limit: int) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise RequestError("Invalid Content-Length.") from error
        if length <= 0:
            raise RequestError("Request requires a nonempty body.")
        if length > limit:
            raise RequestError("Request body is too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        body = self.rfile.read(length)
        if len(body) != length:
            raise RequestError("Incomplete request body.")
        return body

    def _parse_multipart_video(self, content_type: str) -> tuple[str, bytes]:
        """Read the video form part without changing its binary payload."""
        if content_type.split(";", 1)[0].strip().lower() != "multipart/form-data":
            raise RequestError("Content-Type must be multipart/form-data.", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
        body = self._read_body(MAX_VIDEO_BYTES)
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        message = BytesParser(policy=policy.default).parsebytes(header + body)
        if message.is_multipart() and not message.defects:
            for part in message.iter_parts():
                if part.get_param("name", header="content-disposition") != "video":
                    continue
                filename = part.get_filename()
                payload = part.get_payload(decode=True)
                if filename and payload:
                    return filename.replace("\\", "/").rsplit("/", 1)[-1], payload
        raise RequestError("A nonempty video form field is required.")

    def _send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        content = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


class AURADashboardServer(socketserver.ThreadingMixIn, HTTPServer):
    """Threaded HTTP Server for AURA Web Dashboard."""

    daemon_threads = True


def run_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    device: str = "auto",
) -> None:
    """Launch the research dashboard on the local machine."""
    try:
        local = host == "localhost" or IPv4Address(host).is_loopback
    except ValueError:
        local = False
    if not local:
        raise ValueError("The research dashboard only supports localhost or an IPv4 loopback address.")
    if device == "auto":
        try:
            import torch
        except ImportError:
            device = "cpu"
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset_config = None
    if config_path and Path(config_path).is_file():
        try:
            dataset_config = DatasetConfig.load(config_path)
        except Exception as error:
            LOGGER.warning("Could not load dataset config: %s", error)

    engine = None
    if checkpoint_path and Path(checkpoint_path).is_file() and dataset_config:
        try:
            LOGGER.info("Loading model for Web Dashboard from: %s", checkpoint_path)
            ckpt_path = Path(checkpoint_path).resolve()
            model = AURAVideoMAEClassifier(
                num_classes=len(dataset_config.labels),
                id2label={idx: label for label, idx in dataset_config.labels.items()},
                label2id=dataset_config.labels,
            )
            manager = CheckpointManager(ckpt_path.parent)
            manager.load_checkpoint(ckpt_path, model, device=device)
            engine = InferenceEngine(model=model, config=dataset_config, device=device)
        except Exception as error:
            LOGGER.warning("Could not load model checkpoint: %s", error)

    AURADashboardHandler.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    AURADashboardHandler.dataset_config = dataset_config
    AURADashboardHandler.inference_engine = engine
    AURADashboardHandler.device = device
    if engine is not None:
        AURADashboardHandler.server_state_machine.set_ready(str(checkpoint_path) if checkpoint_path else None)
    else:
        AURADashboardHandler.server_state_machine.set_uninitialized()

    server = AURADashboardServer((host, port), AURADashboardHandler)
    url = f"http://{host}:{port}"
    print(f"\n=======================================================")
    print(f"  AURA Aggression Detection Web Dashboard Online")
    print(f"  URL: {url}")
    print(f"=======================================================\n")
    LOGGER.info("Dashboard server running at %s", url)

    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down dashboard server...")
        finally:
            AURADashboardHandler.server_state_machine.stop()
