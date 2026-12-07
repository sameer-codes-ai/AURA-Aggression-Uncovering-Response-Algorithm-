from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aura.web.app import AURADashboardHandler, run_dashboard_server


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
