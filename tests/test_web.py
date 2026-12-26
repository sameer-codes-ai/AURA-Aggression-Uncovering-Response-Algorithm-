from __future__ import annotations

import io
import json
from pathlib import Path
import re

import pytest

from aura.web.app import AURADashboardHandler, RequestError, run_dashboard_server
from scripts.run_dashboard import default_checkpoint, main


class MockSocket:
    """In-memory mock socket for testing SimpleHTTPRequestHandler without OS network calls."""

    def __init__(self, request_bytes: bytes) -> None:
        self._r = io.BytesIO(request_bytes)
        self._w = io.BytesIO()

    def makefile(self, mode: str, *args: object, **kwargs: object) -> io.IOBase:
        if "b" in mode:
            return self._r if "r" in mode else self._w
        return io.TextIOWrapper(self._r if "r" in mode else self._w)

    def sendall(self, data: bytes) -> None:
        self._w.write(data)

    def send(self, data: bytes) -> int:
        self._w.write(data)
        return len(data)

    def close(self) -> None:
        pass

    def settimeout(self, _timeout: float) -> None:
        pass


def test_dashboard_handler_status_endpoint() -> None:
    AURADashboardHandler.checkpoint_path = None
    AURADashboardHandler.dataset_config = None
    AURADashboardHandler.inference_engine = None
    AURADashboardHandler.device = "cpu"

    sock = MockSocket(b"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    AURADashboardHandler(sock, ("127.0.0.1", 8000), None)

    raw_response = sock._w.getvalue()
    assert b"200 OK" in raw_response
    header_end = raw_response.find(b"\r\n\r\n")
    assert header_end != -1
    body = raw_response[header_end + 4 :].decode("utf-8")
    data = json.loads(body)
    assert data["status"] == "online"
    assert data["device"] == "cpu"
    assert "server_state" in data
    assert "server" in data
    assert b"Cache-Control: no-store" in raw_response
    assert b"Cross-Origin-Resource-Policy: same-origin" in raw_response


def test_dashboard_handler_state_endpoint() -> None:
    AURADashboardHandler.checkpoint_path = None
    AURADashboardHandler.dataset_config = None
    AURADashboardHandler.inference_engine = None
    AURADashboardHandler.device = "cpu"

    sock = MockSocket(b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
    AURADashboardHandler(sock, ("127.0.0.1", 8000), None)

    raw_response = sock._w.getvalue()
    assert b"200 OK" in raw_response
    header_end = raw_response.find(b"\r\n\r\n")
    assert header_end != -1
    body = raw_response[header_end + 4 :].decode("utf-8")
    data = json.loads(body)
    assert "server" in data
    assert data["server"]["current_state"] in {"starting", "uninitialized", "ready"}
    assert "active_requests" in data

def test_dashboard_refuses_non_loopback_host() -> None:
    with pytest.raises(ValueError, match="loopback"):
        run_dashboard_server(host="0.0.0.0")


def test_dashboard_restart_uses_independent_server_state(monkeypatch) -> None:
    from aura.state import ServerState
    from aura.web.app import AURADashboardServer

    handlers = []

    def inspect_server(server):
        handler = server.RequestHandlerClass
        assert handler.server_state_machine.state == ServerState.UNINITIALIZED
        handlers.append(handler)

    monkeypatch.setattr(AURADashboardServer, "serve_forever", inspect_server)
    for _ in range(2):
        run_dashboard_server(port=0, device="cpu")
        assert handlers[-1].server_state_machine.state == ServerState.STOPPED
    assert handlers[0].server_state_machine is not handlers[1].server_state_machine
    assert handlers[0].inference_lock is not handlers[1].inference_lock


def test_dashboard_rejects_external_host_and_origin() -> None:
    for request in (
        b"GET /api/status HTTP/1.1\r\nHost: outside.example\r\n\r\n",
        b"POST /api/predict/video HTTP/1.1\r\nHost: localhost:8000\r\nOrigin: https://outside.example\r\n\r\n",
    ):
        sock = MockSocket(request)
        AURADashboardHandler(sock, ("127.0.0.1", 8000), None)
        assert b"403 Forbidden" in sock._w.getvalue()


def test_dashboard_metrics_require_matching_test_report(tmp_path) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.touch()
    metrics = tmp_path / "metrics.json"
    handler = AURADashboardHandler.__new__(AURADashboardHandler)
    handler.inference_engine = object()
    handler.checkpoint_path = checkpoint
    handler.checkpoint_mtime_ns = checkpoint.stat().st_mtime_ns
    handler.checkpoint_sha256 = "a" * 64
    handler.dataset_fingerprint = "b" * 64
    handler.checkpoint_epoch = 19
    handler.metrics_path = metrics

    report = {"split": "test", "checkpoint": str(checkpoint),
              "checkpoint_sha256": "a" * 64, "dataset_fingerprint": "b" * 64,
              "checkpoint_epoch": 19,
              "checkpoint_split_match": True, "accuracy": 0.5}
    metrics.write_text(json.dumps(report), encoding="utf-8")
    assert handler._evaluation_report() == report
    for changes in ({"checkpoint_split_match": False}, {"split": "train"},
                    {"checkpoint_sha256": None}, {"checkpoint_sha256": "c" * 64},
                    {"dataset_fingerprint": "c" * 64}, {"checkpoint_epoch": 999}):
        metrics.write_text(json.dumps({**report, **changes}), encoding="utf-8")
        assert "message" in handler._evaluation_report()
    handler.checkpoint_mtime_ns -= 1
    metrics.write_text(json.dumps(report), encoding="utf-8")
    assert "message" in handler._evaluation_report()


def test_default_checkpoint_excludes_legacy_and_latest(tmp_path: Path) -> None:
    root = tmp_path / "checkpoints"
    run = root / "holdout-seed42-retry"
    run.mkdir(parents=True)
    (root / "best.pt").touch()
    (run / "latest.pt").touch()
    assert default_checkpoint(tmp_path) is None
    (run / "best.pt").touch()
    assert default_checkpoint(tmp_path) == run / "best.pt"
    assert main(["--checkpoint", str(tmp_path / "missing.pt")]) == 2


def test_file_limit_excludes_multipart_headers(monkeypatch) -> None:
    monkeypatch.setattr("aura.web.app.MAX_VIDEO_BYTES", 4)
    handler = AURADashboardHandler.__new__(AURADashboardHandler)
    for payload in (b"1234", b"12345"):
        body = (b'--aura\r\nContent-Disposition: form-data; name="video"; filename="test.mp4"'
                b'\r\n\r\n' + payload + b'\r\n--aura--\r\n')
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        mime = "multipart/form-data; boundary=aura"
        if len(payload) == 4:
            assert handler._parse_multipart_video(mime) == ("test.mp4", payload)
        else:
            with pytest.raises(RequestError) as error:
                handler._parse_multipart_video(mime)
            assert error.value.status == 413


def test_research_page_aggregates_match_displayed_scores() -> None:
    sock = MockSocket(b"GET /research.html HTTP/1.1\r\nHost: localhost\r\n\r\n")
    AURADashboardHandler(sock, ("127.0.0.1", 8000), None)
    response = sock._w.getvalue().decode("utf-8")
    assert "200 OK" in response
    matrix = json.loads(re.search(r"const matrix = (\[.*?\]);", response, re.S)[1])
    support = list(map(sum, matrix))
    predicted = list(map(sum, zip(*matrix)))
    hits = [row[i] for i, row in enumerate(matrix)]
    assert len(matrix) == 12 and sum(support) == 592
    assert hits.count(0) == 5
    assert f"{sum(hits)/sum(support):.2%}" in response
    assert f"{max(support)/sum(support):.2%}" in response
    macro_f1 = sum(2*h/(s+p) for h, s, p in zip(hits, support, predicted)) / len(hits)
    assert f"{macro_f1:.4f}" in response


@pytest.mark.parametrize("asset", [
    "index.html", "main.js", "styles.css", "standby.webp", "inter.woff2", "inter-license.txt",
])
def test_dashboard_serves_bundled_assets(asset: str) -> None:
    request = f"GET /{asset} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode("ascii")
    sock = MockSocket(request)
    AURADashboardHandler(sock, ("127.0.0.1", 8000), None)
    headers, _, payload = sock._w.getvalue().partition(b"\r\n\r\n")
    assert b"200 OK" in headers and payload
    if asset == "standby.webp":
        assert payload[8:12] == b"WEBP"
    elif asset == "inter.woff2":
        assert payload.startswith(b"wOF2")
