"""Tests for Interactive Engine Viewer Step 01 backend, HTTP security, UI, and errors."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

# Import lunar_surface_mapping first so CMake build-tree PYTHONPATH wins before appending repo python/.
import lunar_surface_mapping as lsm  # noqa: E402, F401

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = str(_REPO_ROOT / "python")
if _PYTHON_DIR not in sys.path:
    sys.path.append(_PYTHON_DIR)

from lunar_viewer import ViewerConfig, ViewerServer, create_viewer_server  # noqa: E402
from lunar_viewer.backend import EXPECTED_NATIVE_FUNCTIONS  # noqa: E402

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_POLAR_CRS = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")


class _MemorySocket:
    """In-memory stream pair exercising BaseHTTPRequestHandler wire framing inside sandboxes."""

    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self.out = io.BytesIO()

    def makefile(self, mode: str, *_args: object, **_kwargs: object) -> io.BytesIO:
        return self._in if "r" in mode else self.out

    def sendall(self, data: bytes) -> None:
        self.out.write(data)


def _http_request(
    server: ViewerServer, path: str, *, method: str = "GET"
) -> tuple[int, dict[str, str], bytes]:
    raw_req = f"{method} {path} HTTP/1.1\r\nHost: {server.server_address[0]}\r\nConnection: close\r\n\r\n".encode(
        "ascii"
    )
    sock = _MemorySocket(raw_req)
    server.RequestHandlerClass(sock, ("127.0.0.1", 55555), server)
    raw_resp = sock.out.getvalue()
    head, _, body = raw_resp.partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status_code = int(lines[0].split(" ", 2)[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_code, headers, body


def _run_server(config: ViewerConfig) -> tuple[ViewerServer, threading.Thread]:
    server = create_viewer_server(config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_server(server: ViewerServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _write_test_dem(path: Path, values: np.ndarray, *, dx: float = 5.0, dy: float = 5.0) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype=values.dtype,
        crs=_POLAR_CRS,
        transform=from_origin(-50.0, 100.0, dx, dy),
        nodata=np.nan if values.dtype.kind == "f" else None,
    ) as dst:
        dst.write(values, 1)
    return path


def _make_fake_png(path: Path) -> Path:
    path.write_bytes(_PNG_SIGNATURE + b"\x00\x00\x00\rIHDR" + b"\x00" * 17 + b"\x00\x00\x00\x00IEND\xaeB`\x82")
    return path


def test_viewer_rejects_non_loopback_hosts_and_invalid_ports() -> None:
    for bad_host in ("0.0.0.0", "localhost", "192.168.1.10", "::1"):
        with pytest.raises(ValueError, match="127.0.0.1"):
            ViewerConfig(host=bad_host, port=0)

    for bad_port in (-1, 65536):
        with pytest.raises(ValueError, match="port"):
            ViewerConfig(host="127.0.0.1", port=bad_port)


def test_server_lifecycle_frontend_assets_and_security_headers(tmp_path: Path) -> None:
    dem_path = _write_test_dem(tmp_path / "dem.tif", np.full((6, 8), 10.0, dtype=np.float32))
    preview_path = _make_fake_png(tmp_path / "preview.png")
    config = ViewerConfig(
        host="127.0.0.1",
        port=0,
        dem_path=dem_path,
        preview_path=preview_path,
        acquisition_record_path=tmp_path / "missing_acq.json",
    )
    server, thread = _run_server(config)
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert server.server_address[1] > 0
        assert thread.is_alive()

        status_health, headers_health, body_health = _http_request(server, "/api/health")
        assert status_health == 200
        assert headers_health.get("x-content-type-options") == "nosniff"
        assert headers_health.get("cache-control") == "no-store"
        assert "default-src 'self'" in headers_health.get("content-security-policy", "")
        health: dict[str, Any] = json.loads(body_health.decode("utf-8"))
        assert health["status"] == "ok" and health["bind_host"] == "127.0.0.1"

        status_html, _, body_html = _http_request(server, "/")
        html = body_html.decode("utf-8")
        assert status_html == 200
        assert "<!DOCTYPE html>" in html
        assert "Engine 01" in html
        assert "Dataset Information" in html
        assert "Terrain Layers" in html
        assert "Scientific Metadata" in html
        assert "Previously Generated Static Output" in html
        assert "http://" not in html and "https://" not in html

        status_css, _, body_css = _http_request(server, "/static/styles.css")
        assert status_css == 200
        assert "--bg-canvas" in body_css.decode("utf-8")
        assert "http://" not in body_css.decode("utf-8") and "https://" not in body_css.decode("utf-8")

        status_js, _, body_js = _http_request(server, "/static/app.js")
        js = body_js.decode("utf-8")
        assert status_js == 200
        assert "/api/engine-status" in js
        assert "/api/dataset-info" in js
        assert "/api/preview/site04-elevation" in js
    finally:
        _stop_server(server, thread)
    assert not thread.is_alive()


def test_engine_status_dataset_info_and_preview_integration(tmp_path: Path) -> None:
    elev = np.arange(48, dtype=np.float32).reshape(6, 8)
    elev[0, 0] = np.nan
    dem_path = _write_test_dem(tmp_path / "synthetic_dem.tif", elev, dx=4.0, dy=6.0)
    preview_path = _make_fake_png(tmp_path / "site04_elevation_preview.png")

    config = ViewerConfig(
        host="127.0.0.1",
        port=0,
        dem_path=dem_path,
        preview_path=preview_path,
        acquisition_record_path=tmp_path / "missing_acq.json",
    )
    server, thread = _run_server(config)
    try:
        st_code, _, st_body = _http_request(server, "/api/engine-status")
        assert st_code == 200
        engine_payload = json.loads(st_body.decode("utf-8"))
        assert engine_payload["available"] is True
        assert engine_payload["status"] == "operational"
        assert engine_payload["native_probe_passed"] is True
        assert tuple(engine_payload["verified_functions"]) == EXPECTED_NATIVE_FUNCTIONS

        ds_code, _, ds_body = _http_request(server, "/api/dataset-info")
        assert ds_code == 200
        ds_payload = json.loads(ds_body.decode("utf-8"))
        assert ds_payload["available"] is True
        assert ds_payload["raster"]["width"] == 8
        assert ds_payload["raster"]["height"] == 6
        assert ds_payload["spatial"]["pixel_size_xy"] == [4.0, 6.0]
        assert ds_payload["spatial"]["is_projected"] is True
        assert ds_payload["spatial"]["is_north_up_unrotated"] is True

        stats = ds_payload["elevation_statistics"]
        assert stats["available"] is True
        assert stats["valid_cells"] == 47
        assert stats["invalid_cells"] == 1
        assert stats["minimum_m"] == pytest.approx(1.0)
        assert stats["maximum_m"] == pytest.approx(47.0)
        assert stats["mean_m"] == pytest.approx(24.0)

        assert ds_payload["preview"]["available"] is True
        assert ds_payload["preview"]["source_type"] == "pregenerated_static_output"

        pv_code, pv_headers, pv_bytes = _http_request(server, "/api/preview/site04-elevation")
        assert pv_code == 200
        assert pv_headers["content-type"] == "image/png"
        assert pv_bytes == preview_path.read_bytes()
    finally:
        _stop_server(server, thread)


def test_controlled_error_handling_and_path_isolation(tmp_path: Path) -> None:
    good_dem = _write_test_dem(tmp_path / "good.tif", np.ones((5, 5), dtype=np.float32))
    corrupt_dem = tmp_path / "corrupt.tif"
    corrupt_dem.write_bytes(b"not a valid geotiff")

    cfg_missing_ext = ViewerConfig(
        host="127.0.0.1",
        port=0,
        dem_path=good_dem,
        preview_path=tmp_path / "missing_preview.png",
        acquisition_record_path=tmp_path / "missing.json",
        native_module_name="lunar_surface_mapping._definitely_missing_extension",
    )
    server, thread = _run_server(cfg_missing_ext)
    try:
        code, _, body = _http_request(server, "/api/engine-status")
        assert code == 503
        err_payload = json.loads(body.decode("utf-8"))
        assert err_payload["available"] is False
        assert err_payload["error"]["code"] == "native_extension_unavailable"

        dcode, _, dbody = _http_request(server, "/api/dataset-info")
        assert dcode == 200
        dpayload = json.loads(dbody.decode("utf-8"))
        assert dpayload["available"] is True
        assert dpayload["elevation_statistics"]["available"] is False
        assert dpayload["preview"]["available"] is False

        pcode, _, pbody = _http_request(server, "/api/preview/site04-elevation")
        assert pcode == 404
        assert json.loads(pbody.decode("utf-8"))["error"]["code"] == "preview_not_found"

        for bad_route in (
            "/README.md",
            "/cpp/bindings.cpp",
            "/../.gitignore",
            "/static/../backend.py",
            "/data/raw/lola/Site04_final_adj_5mpp_surf.tif",
        ):
            r_code, _, r_body = _http_request(server, bad_route)
            assert r_code == 404
            assert json.loads(r_body.decode("utf-8"))["error"]["code"] == "not_found"

        for bad_method in ("POST", "PUT", "DELETE"):
            m_code, _, m_body = _http_request(server, "/api/engine-status", method=bad_method)
            assert m_code == 405
            assert json.loads(m_body.decode("utf-8"))["error"]["code"] == "method_not_allowed"
    finally:
        _stop_server(server, thread)

    cfg_missing_dem = ViewerConfig(
        host="127.0.0.1",
        port=0,
        dem_path=tmp_path / "does_not_exist.tif",
        preview_path=tmp_path / "missing_preview.png",
    )
    server_b, thread_b = _run_server(cfg_missing_dem)
    try:
        code, _, body = _http_request(server_b, "/api/dataset-info")
        assert code == 404
        assert json.loads(body.decode("utf-8"))["error"]["code"] == "dataset_not_found"
    finally:
        _stop_server(server_b, thread_b)

    cfg_corrupt = ViewerConfig(
        host="127.0.0.1",
        port=0,
        dem_path=corrupt_dem,
        preview_path=tmp_path / "missing_preview.png",
    )
    server_c, thread_c = _run_server(cfg_corrupt)
    try:
        code, _, body = _http_request(server_c, "/api/dataset-info")
        assert code == 500
        assert json.loads(body.decode("utf-8"))["error"]["code"] == "dataset_unreadable"
    finally:
        _stop_server(server_c, thread_c)


def test_site04_live_endpoint_when_acquired() -> None:
    site04_tif = _REPO_ROOT / "data/raw/lola/Site04_final_adj_5mpp_surf.tif"
    if not site04_tif.is_file():
        pytest.skip("Site04 GeoTIFF not acquired")

    config = ViewerConfig(host="127.0.0.1", port=0)
    server, thread = _run_server(config)
    try:
        code, _, body = _http_request(server, "/api/dataset-info")
        assert code == 200
        payload = json.loads(body.decode("utf-8"))
        assert payload["raster"]["width"] == 3200 and payload["raster"]["height"] == 3200
        assert payload["elevation_statistics"]["valid_cells"] == 10_240_000
        assert payload["acquisition_metadata"]["reference_frame"] == "MOON_ME"
        assert payload["acquisition_metadata"]["ephemeris"] == "DE421"

        preview_file = _REPO_ROOT / "outputs/maps/site04_elevation_preview.png"
        if preview_file.is_file():
            pv_code, _, pv_bytes = _http_request(server, "/api/preview/site04-elevation")
            assert pv_code == 200
            assert pv_bytes == preview_file.read_bytes()
    finally:
        _stop_server(server, thread)


def test_launch_viewer_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(_REPO_ROOT / "python/launch_viewer.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "127.0.0.1" in proc.stdout
