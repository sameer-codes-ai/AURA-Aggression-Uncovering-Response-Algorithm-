"""Web application server for AURA real-time dashboard and REST API."""

from __future__ import annotations

import cgi
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler
import json
import logging
from pathlib import Path
import socketserver
import time
from typing import Any

from aura.config import DatasetConfig
from aura.inference import InferenceEngine, PredictionResult
from aura.model import AURAVideoMAEClassifier, ModelError
from aura.training import CheckpointManager

LOGGER = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AURADashboardHandler(SimpleHTTPRequestHandler):
    """HTTP Request Handler for AURA Web Dashboard and REST APIs."""

    checkpoint_path: Path | None = None
    dataset_config: DatasetConfig | None = None
    inference_engine: InferenceEngine | None = None
    device: str = "cpu"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def do_GET(self) -> None:
        """Handle HTTP GET requests for static files and REST APIs."""
        url_path = self.path.split("?")[0]

        if url_path == "/":
            self.path = "/index.html"
            return super().do_GET()

        if url_path == "/api/status":
            self._send_json({
                "status": "online",
                "model_loaded": self.inference_engine is not None,
                "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
                "device": self.device,
                "labels": list(self.dataset_config.labels.keys()) if self.dataset_config else [],
            })
            return

        if url_path == "/api/metrics":
            metrics_path = Path("outputs/metrics.json").resolve()
            if metrics_path.is_file():
                try:
                    data = json.loads(metrics_path.read_text(encoding="utf-8"))
                    self._send_json(data)
                    return
                except Exception as err:
                    LOGGER.warning("Error reading metrics.json: %s", err)
            self._send_json({"message": "No evaluation metrics found. Run 'python scripts/evaluate.py' first."})
            return

        if url_path.startswith("/outputs/"):
            file_path = Path(self.path.lstrip("/")).resolve()
            if file_path.is_file() and file_path.is_relative_to(Path.cwd() / "outputs"):
                self.directory = str(Path.cwd())
                return super().do_GET()

        return super().do_GET()

    def do_POST(self) -> None:
        """Handle HTTP POST requests for video inference and predictions."""
        if self.path == "/api/predict/video":
            content_type = self.headers.get("Content-Type", "")
            if "multipart/form-data" not in content_type:
                self._send_json({"error": "Content-Type must be multipart/form-data"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                form = cgi.FieldStorage(
                    fp=self.rfile,
                    headers=self.headers,
                    environ={"REQUEST_METHOD": "POST", "CONTENT_TYPE": content_type},
                )
                if "video" not in form:
                    self._send_json({"error": "Missing 'video' file in form data"}, status=HTTPStatus.BAD_REQUEST)
                    return

                field_item = form["video"]
                filename = field_item.filename or "uploaded_video.mp4"
                video_bytes = field_item.file.read()

                temp_dir = Path("outputs/web_uploads").resolve()
                temp_dir.mkdir(parents=True, exist_ok=True)

                saved_video = temp_dir / f"{int(time.time())}_{filename}"
                saved_video.write_bytes(video_bytes)

                if self.inference_engine is None:
                    self._send_json({
                        "filename": filename,
                        "status": "received",
                        "notice": "Model not loaded; upload saved successfully.",
                        "file_path": str(saved_video),
                    })
                    return

                annotated_out = temp_dir / f"annotated_{saved_video.name}"
                res_path = self.inference_engine.process_video(saved_video, output_path=annotated_out, stride=4)

                self._send_json({
                    "filename": filename,
                    "status": "processed",
                    "annotated_video_url": f"/outputs/web_uploads/{annotated_out.name}",
                    "file_path": str(saved_video),
                })
            except Exception as error:
                LOGGER.exception("Error processing video upload")
                self._send_json({"error": str(error)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send_json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)

    def _send_json(self, data: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        content = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Access-Control-Allow-Origin", "*")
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
    """Launch the AURA Web Dashboard HTTP Server."""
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

    server = AURADashboardServer((host, port), AURADashboardHandler)
    url = f"http://{host}:{port}"
    print(f"\n=======================================================")
    print(f"  AURA Aggression Detection Web Dashboard Online")
    print(f"  URL: {url}")
    print(f"=======================================================\n")
    LOGGER.info("Dashboard server running at %s", url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server...")
        server.shutdown()
