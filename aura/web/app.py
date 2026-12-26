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
import re
import socketserver
from threading import Lock
import time
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image

from aura.config import DatasetConfig
from aura.inference import InferenceEngine
from aura.model import AURAVideoMAEClassifier
from aura.state import ServerStateMachine, VideoUploadState
from aura.training import CheckpointManager

LOGGER = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
RESEARCH_REPORT = STATIC_DIR.parents[2] / "docs" / "index.html"
MAX_VIDEO_BYTES = 64 * 1024 * 1024
MAX_CLIP_BYTES = 2 * 1024 * 1024
MAX_VIDEO_FRAMES = 600
MAX_VIDEO_PIXELS = 1920 * 1080
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"}


class RequestError(ValueError):
    """An invalid request with an HTTP response code."""

    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


class AURADashboardHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler for AURA Web Dashboard and REST APIs."""

    checkpoint_path: Path | None = None
    checkpoint_epoch: int | None = None
    checkpoint_mtime_ns: int | None = None
    checkpoint_sha256: str | None = None
    dataset_fingerprint: str | None = None
    metrics_path: Path | None = None
    dataset_config: DatasetConfig | None = None
    inference_engine: InferenceEngine | None = None
    device: str = "cpu"
    server_state_machine: ServerStateMachine = ServerStateMachine()
    inference_lock = Lock()
    timeout = 30

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    def do_HEAD(self) -> None:
        self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)

    def _local_request(self) -> bool:
        """Reject requests for another origin, including DNS rebinding hosts."""
        host = self.headers.get("Host", "").lower()
        try:
            parsed = urlsplit(f"http://{host}")
            local = parsed.hostname == "localhost" or IPv4Address(parsed.hostname).is_loopback
            if parsed.path or parsed.username or parsed.query or parsed.fragment:
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{host}":
                return False
            return local
        except (ValueError, TypeError):
            return False

    def do_GET(self) -> None:
        """Handle HTTP GET requests for static files and REST APIs."""
        if not self._local_request():
            self._send_json({"error": "Only local-origin requests are supported."}, HTTPStatus.FORBIDDEN)
            return
        url_path = self.path.split("?")[0]

        if url_path == "/":
            self.path = "/index.html"
            return super().do_GET()

        if url_path == "/research.html":
            self.directory = str(RESEARCH_REPORT.parent)
            self.path = "/" + RESEARCH_REPORT.name
            return super().do_GET()

        if url_path == "/api/status":
            engine_snapshot = self.inference_engine.get_state_snapshot() if self.inference_engine else None
            self._send_json({
                "status": "online",
                "epoch": self.checkpoint_epoch,
                "checkpoint_sha256": self.checkpoint_sha256,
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
            self._send_json(self._evaluation_report())
            return

        if re.fullmatch(r"/outputs/web_uploads/annotated_[0-9a-f]{32}\.webm", url_path):
            uploads = (Path.cwd() / "outputs" / "web_uploads").resolve()
            file_path = (uploads / Path(url_path).name).resolve()
            if file_path.is_file() and file_path.is_relative_to(uploads):
                self.directory = str(Path.cwd())
                return super().do_GET()

        if url_path in {"/index.html", "/styles.css", "/main.js", "/standby.webp",
                        "/inter.woff2", "/inter-license.txt"}:
            return super().do_GET()
        self.send_error(HTTPStatus.NOT_FOUND)

    def _evaluation_report(self) -> dict[str, Any]:
        """Show only a held-out report for the checkpoint loaded by this server."""
        message = {"message": "No matching held-out test report is available for the loaded checkpoint."}
        if (self.inference_engine is None or self.checkpoint_path is None
                or not self.checkpoint_sha256 or not self.dataset_fingerprint):
            return message
        checkpoint = self.checkpoint_path.resolve()
        candidate = self.metrics_path or Path("outputs") / checkpoint.parent.name / "metrics.json"
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            checkpoint_stat = checkpoint.stat()
            if (data.get("split") != "test" or data.get("checkpoint_split_match") is not True
                    or data.get("checkpoint_sha256") != self.checkpoint_sha256
                    or data.get("checkpoint_epoch") != self.checkpoint_epoch
                    or data.get("dataset_fingerprint") != self.dataset_fingerprint
                    or (self.dataset_config is not None and data.get("confusion_labels") !=
                        sorted(self.dataset_config.labels, key=self.dataset_config.labels.get))
                    or (self.checkpoint_mtime_ns is not None
                        and checkpoint_stat.st_mtime_ns != self.checkpoint_mtime_ns)):
                return message
            return data
        except (OSError, ValueError, TypeError, AttributeError):
            return message

    def do_POST(self) -> None:
        """Handle HTTP POST requests for video inference and predictions."""
        if not self._local_request():
            self._send_json({"error": "Only local-origin requests are supported."}, HTTPStatus.FORBIDDEN)
            return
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
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            LOGGER.debug("Client left before prediction completed.")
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
        output = temp_dir / f"annotated_{upload_id}.webm"
        try:
            source.write_bytes(video_bytes)
            engine.process_video(source, output_path=output, max_frames=MAX_VIDEO_FRAMES,
                                 max_pixels=MAX_VIDEO_PIXELS)
            prediction = engine.last_prediction
            if prediction is None or not output.is_file() or not output.stat().st_size:
                raise RuntimeError("Inference returned no video prediction.")
        except ValueError as error:
            output.unlink(missing_ok=True)
            raise RequestError(str(error)) from error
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
        # Allow multipart boundaries and headers in addition to the file itself.
        body = self._read_body(MAX_VIDEO_BYTES + 16 * 1024)
        header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        message = BytesParser(policy=policy.default).parsebytes(header + body)
        if message.is_multipart() and not message.defects:
            for part in message.iter_parts():
                if part.get_param("name", header="content-disposition") != "video":
                    continue
                filename = part.get_filename()
                payload = part.get_payload(decode=True)
                if filename and payload:
                    if len(payload) > MAX_VIDEO_BYTES:
                        raise RequestError("Video exceeds the upload limit.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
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
    metrics_path: str | Path | None = None,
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
    epoch = None
    digest = fingerprint = None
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
            checkpoint = manager.load_checkpoint(ckpt_path, model, device=device)
            epoch = checkpoint.get("epoch")
            digest = checkpoint["checkpoint_sha256"]
            fingerprint = ((checkpoint.get("config") or {}).get("trainer") or {}).get("dataset_fingerprint")
            del checkpoint
            engine = InferenceEngine(model=model, config=dataset_config, device=device)
        except Exception as error:
            LOGGER.warning("Could not load model checkpoint: %s", error)

    # Bind a fresh handler class to each server. A stopped server or a worker
    # still finishing its last request must not affect another server's state.
    class Handler(AURADashboardHandler):
        server_state_machine = ServerStateMachine()
        inference_lock = Lock()

    Handler.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
    Handler.checkpoint_epoch = epoch if engine else None
    Handler.checkpoint_sha256 = digest if engine else None
    Handler.dataset_fingerprint = fingerprint if engine else None
    Handler.checkpoint_mtime_ns = (
        Path(checkpoint_path).stat().st_mtime_ns if engine is not None else None
    )
    Handler.metrics_path = Path(metrics_path) if metrics_path else None
    Handler.dataset_config = dataset_config
    Handler.inference_engine = engine
    Handler.device = device
    if engine is not None:
        Handler.server_state_machine.set_ready(str(checkpoint_path) if checkpoint_path else None)
    else:
        Handler.server_state_machine.set_uninitialized()

    server = AURADashboardServer((host, port), Handler)
    url = f"http://{host}:{server.server_port}"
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
            Handler.server_state_machine.stop()
