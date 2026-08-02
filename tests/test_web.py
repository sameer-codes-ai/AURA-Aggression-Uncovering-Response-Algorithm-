from __future__ import annotations

import json
from pathlib import Path
from urllib.request import urlopen

import pytest

from aura.web.app import AURADashboardHandler, AURADashboardServer


def test_dashboard_handler_status_endpoint(tmp_path: Path) -> None:
    AURADashboardHandler.checkpoint_path = None
    AURADashboardHandler.dataset_config = None
    AURADashboardHandler.inference_engine = None
    AURADashboardHandler.device = "cpu"

    server = AURADashboardServer(("127.0.0.1", 0), AURADashboardHandler)
    port = server.server_address[1]

    import threading
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        url = f"http://127.0.0.1:{port}/api/status"
        with urlopen(url) as response:
            assert response.status == 200
            data = json.loads(response.read().decode("utf-8"))
            assert data["status"] == "online"
            assert data["device"] == "cpu"
    finally:
        server.shutdown()
