"""Localhost-only standard-library HTTP server for Interactive Engine Viewer Step 01."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .backend import ViewerBackend, ViewerConfig, default_viewer_config

_STATIC_DIR = Path(__file__).resolve().parent / "static"

_ALLOWED_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/static/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("Cache-Control", "no-store"),
    ("Referrer-Policy", "no-referrer"),
    ("Connection", "close"),
    ("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'"),
)


class ViewerServer(ThreadingHTTPServer):
    """Threading HTTP server restricted exclusively to 127.0.0.1 with explicit route dispatch."""

    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, config: ViewerConfig, backend: ViewerBackend) -> None:
        if config.host != "127.0.0.1":
            raise ValueError("ViewerServer must bind exclusively to 127.0.0.1")
        self.viewer_config = config
        self.backend = backend
        super().__init__((config.host, config.port), _ViewerRequestHandler)

    @property
    def base_url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}"


class _ViewerRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler allowing only vetted UI assets and read-only Engine 01 API routes."""

    server: ViewerServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - signature required by BaseHTTPRequestHandler
        # Suppress default per-request stderr noise during automated testing and normal local hosting.
        return

    def _send_bytes(self, status_code: int, content_type: str, body: bytes) -> None:
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for name, value in _SECURITY_HEADERS:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
        self._send_bytes(status_code, "application/json; charset=utf-8", encoded)

    def _handle_method_not_allowed(self) -> None:
        self._send_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {
                "available": False,
                "error": {
                    "code": "method_not_allowed",
                    "message": "Only GET requests are supported in Step 01.",
                },
            },
        )

    def do_POST(self) -> None:
        self._handle_method_not_allowed()

    def do_PUT(self) -> None:
        self._handle_method_not_allowed()

    def do_DELETE(self) -> None:
        self._handle_method_not_allowed()

    def do_GET(self) -> None:
        route = urlsplit(self.path).path

        if route in _ALLOWED_STATIC_FILES:
            filename, content_type = _ALLOWED_STATIC_FILES[route]
            asset_path = _STATIC_DIR / filename
            if not asset_path.is_file():
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {
                        "available": False,
                        "error": {
                            "code": "static_asset_missing",
                            "message": f"Static application file '{filename}' is missing.",
                        },
                    },
                )
                return
            self._send_bytes(HTTPStatus.OK, content_type, asset_path.read_bytes())
            return

        if route == "/api/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "bind_host": "127.0.0.1",
                    "port": int(self.server.server_address[1]),
                    "step": "Interactive Engine Viewer Step 01",
                },
            )
            return

        if route == "/api/engine-status":
            status_code, payload = self.server.backend.get_engine_status()
            self._send_json(status_code, payload)
            return

        if route == "/api/dataset-info":
            status_code, payload = self.server.backend.get_dataset_info()
            self._send_json(status_code, payload)
            return

        if route == "/api/preview/site04-elevation":
            status_code, png_bytes, error_payload = self.server.backend.get_preview_png()
            if error_payload is not None:
                self._send_json(status_code, error_payload)
                return
            self._send_bytes(HTTPStatus.OK, "image/png", png_bytes)
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {
                "available": False,
                "error": {
                    "code": "not_found",
                    "message": "Endpoint not found. Arbitrary file and repository paths are not exposed.",
                },
            },
        )


def create_viewer_server(config: ViewerConfig | None = None) -> ViewerServer:
    """Create a configured ThreadingHTTPServer bound strictly to 127.0.0.1."""
    resolved = config if config is not None else default_viewer_config()
    backend = ViewerBackend(resolved)
    return ViewerServer(resolved, backend)
