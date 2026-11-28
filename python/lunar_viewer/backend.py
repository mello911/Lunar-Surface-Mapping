"""Backend service probing Engine 01 C++23 capabilities and Site04 RasterDEM metadata."""

from __future__ import annotations

import importlib
import json
import math
import platform
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pybind11
import rasterio
from rasterio.errors import RasterioError

from lunar_surface_mapping.raster import load_dem

EXPECTED_NATIVE_FUNCTIONS: tuple[str, ...] = (
    "elevation_statistics",
    "terrain_gradient",
    "terrain_slope",
    "terrain_aspect",
    "surface_roughness",
    "sum_array",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _display_repo_path(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.name


def _format_nodata(nodata: float | None) -> str | float | None:
    if nodata is None:
        return None
    if isinstance(nodata, float) and math.isnan(nodata):
        return "NaN"
    return nodata


@dataclass(frozen=True, slots=True)
class ViewerConfig:
    """Configuration for the local-only Engine 01 workstation server."""

    host: str = "127.0.0.1"
    port: int = 8765
    repo_root: Path = field(default_factory=_repo_root)
    dem_path: Path | None = None
    preview_path: Path | None = None
    acquisition_record_path: Path | None = None
    native_module_name: str = "lunar_surface_mapping._lunar_surface_mapping"

    def __post_init__(self) -> None:
        if self.host != "127.0.0.1":
            raise ValueError("viewer server must bind exclusively to 127.0.0.1")
        if self.port < 0 or self.port > 65535:
            raise ValueError(f"port must be in [0, 65535], got {self.port}")
        root = Path(self.repo_root).resolve()
        object.__setattr__(self, "repo_root", root)
        object.__setattr__(
            self,
            "dem_path",
            Path(self.dem_path) if self.dem_path is not None else root / "data/raw/lola/Site04_final_adj_5mpp_surf.tif",
        )
        object.__setattr__(
            self,
            "preview_path",
            Path(self.preview_path)
            if self.preview_path is not None
            else root / "outputs/maps/site04_elevation_preview.png",
        )
        object.__setattr__(
            self,
            "acquisition_record_path",
            Path(self.acquisition_record_path)
            if self.acquisition_record_path is not None
            else root / "research/documentation/lola_site04.json",
        )


def default_viewer_config(*, port: int = 8765) -> ViewerConfig:
    """Return standard local workstation configuration rooted at this repository."""
    return ViewerConfig(host="127.0.0.1", port=port)


class ViewerBackend:
    """Thread-safe inspector for native C++23 engine state, Site04 DEM metadata, and previews."""

    def __init__(self, config: ViewerConfig | None = None) -> None:
        self.config = config if config is not None else default_viewer_config()
        self._lock = threading.Lock()
        self._dataset_cache_key: tuple[str, int, int, bool] | None = None
        self._dataset_cache_payload: tuple[int, dict[str, Any]] | None = None

    def _run_native_probe(self) -> tuple[bool, Any | None, dict[str, Any]]:
        """Attempt live import and numerical verification of the C++23 pybind11 extension."""
        try:
            native = importlib.import_module(self.config.native_module_name)
        except (ImportError, OSError) as exc:
            return (
                False,
                None,
                {
                    "code": "native_extension_unavailable",
                    "message": f"Failed to import native C++23 module '{self.config.native_module_name}': {exc}",
                    "recovery_hint": "Build the C++23 Release extension with CMake and set PYTHONPATH appropriately.",
                },
            )

        missing = [name for name in EXPECTED_NATIVE_FUNCTIONS if not callable(getattr(native, name, None))]
        if missing:
            return (
                False,
                None,
                {
                    "code": "native_symbols_missing",
                    "message": f"Native module '{self.config.native_module_name}' is missing expected callables: {', '.join(missing)}",
                    "recovery_hint": "Rebuild the _lunar_surface_mapping extension cleanly.",
                },
            )

        try:
            # Verify real C++23 execution against an analytical 3x3 inclined plane (dz/dx = 0.5, dz/dy = -0.25).
            dx, dy = 4.0, 6.0
            cols = np.arange(3, dtype=np.float64) * dx
            rows = np.arange(3, dtype=np.float64) * (-dy)
            xg, yg = np.meshgrid(cols, rows)
            elev = (0.5 * xg - 0.25 * yg + 100.0).astype(np.float32)
            mask = np.ones((3, 3), dtype=bool)

            stats = native.elevation_statistics(elev, mask)
            dz_dx, dz_dy, grad_valid = native.terrain_gradient(elev, mask, dx, dy)
            slope, slope_valid = native.terrain_slope(dz_dx, dz_dy, grad_valid)
            aspect, asp_valid = native.terrain_aspect(dz_dx, dz_dy, grad_valid)
            roughness, rough_valid = native.surface_roughness(elev, mask, dx, dy)
            total = float(native.sum_array(elev.ravel()))

            if (
                int(stats[0]) != 9
                or not bool(grad_valid[1, 1])
                or not bool(slope_valid[1, 1])
                or not bool(asp_valid[1, 1])
                or not bool(rough_valid[1, 1])
                or abs(float(dz_dx[1, 1]) - 0.5) > 1e-6
                or abs(float(dz_dy[1, 1]) - (-0.25)) > 1e-6
                or abs(float(slope[1, 1]) - math.degrees(math.atan(math.hypot(0.5, -0.25)))) > 1e-4
                or abs(float(aspect[1, 1]) - (math.degrees(math.atan2(-0.5, 0.25)) % 360.0)) > 1e-4
                or abs(float(roughness[1, 1])) > 1e-5
                or not math.isfinite(total)
            ):
                return (
                    False,
                    None,
                    {
                        "code": "native_probe_failed",
                        "message": "Native C++23 verification probe produced unexpected numerical outputs.",
                        "recovery_hint": "Rebuild and run pytest before relying on computed terrain results.",
                    },
                )
        except Exception as exc:  # noqa: BLE001 - convert native binding exceptions into controlled JSON error payload
            return (
                False,
                None,
                {
                    "code": "native_execution_error",
                    "message": f"Native C++23 execution check failed: {exc}",
                    "recovery_hint": "Rebuild the Release C++23 target and rerun integration tests.",
                },
            )

        return True, native, {}

    def get_engine_status(self) -> tuple[int, dict[str, Any]]:
        """Return HTTP status code and live Engine 01 native extension diagnostics."""
        available, native, error_info = self._run_native_probe()
        checked_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        runtime_info = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "proj": rasterio.__proj_version__,
            "matplotlib": matplotlib.__version__,
            "pybind11": pybind11.__version__,
        }

        if not available or native is None:
            return 503, {
                "available": False,
                "status": "unavailable",
                "engine_name": "Engine 01 — Lunar Terrain Processing Engine",
                "release_version": "v0.1.0",
                "checked_at_utc": checked_at,
                "native_module_name": self.config.native_module_name,
                "native_probe_passed": False,
                "error": error_info,
                "runtime": runtime_info,
            }

        raw_file = getattr(native, "__file__", None)
        module_path = _display_repo_path(Path(raw_file), self.config.repo_root) if raw_file else "in-memory"
        return 200, {
            "available": True,
            "status": "operational",
            "engine_name": "Engine 01 — Lunar Terrain Processing Engine",
            "release_version": "v0.1.0",
            "checked_at_utc": checked_at,
            "native_module_name": self.config.native_module_name,
            "native_module_path": module_path,
            "native_probe_passed": True,
            "verified_functions": list(EXPECTED_NATIVE_FUNCTIONS),
            "runtime": runtime_info,
        }

    def _load_acquisition_metadata(self) -> dict[str, Any] | None:
        rec_path = self.config.acquisition_record_path
        if rec_path is None or not rec_path.is_file():
            return None
        try:
            return json.loads(rec_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _inspect_preview_status(self) -> dict[str, Any]:
        preview_path = self.config.preview_path
        assert preview_path is not None
        display_path = _display_repo_path(preview_path, self.config.repo_root)
        if not preview_path.is_file():
            return {
                "available": False,
                "url": "/api/preview/site04-elevation",
                "source_path": display_path,
                "source_type": "pregenerated_static_output",
                "notice": "Previously generated static elevation preview image is not present on disk.",
                "recovery_hint": "Generate Site04 outputs or restore the elevation preview PNG.",
            }
        stat = preview_path.stat()
        mtime_utc = datetime.fromtimestamp(stat.st_mtime, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "available": True,
            "url": "/api/preview/site04-elevation",
            "source_path": display_path,
            "filename": preview_path.name,
            "size_bytes": int(stat.st_size),
            "modified_at_utc": mtime_utc,
            "source_type": "pregenerated_static_output",
            "notice": (
                "Initial visualization is a previously generated static PNG output "
                f"({display_path}); live map interaction and live terrain computation are disabled in Step 01."
            ),
        }

    def get_dataset_info(self) -> tuple[int, dict[str, Any]]:
        """Inspect Site04 DEM metadata via load_dem() and live elevation_statistics() when native engine is available."""
        dem_path = self.config.dem_path
        assert dem_path is not None
        display_dem_path = _display_repo_path(dem_path, self.config.repo_root)
        preview_info = self._inspect_preview_status()

        if not dem_path.exists():
            return 404, {
                "available": False,
                "dataset_path": display_dem_path,
                "preview": preview_info,
                "error": {
                    "code": "dataset_not_found",
                    "message": f"Dataset not found at '{display_dem_path}'.",
                    "recovery_hint": "Run python/acquire_lola_site04.py to download and verify Site04.",
                },
            }

        if dem_path.is_dir():
            return 400, {
                "available": False,
                "dataset_path": display_dem_path,
                "preview": preview_info,
                "error": {
                    "code": "dataset_is_directory",
                    "message": f"Configured DEM path '{display_dem_path}' is a directory, not a GeoTIFF file.",
                    "recovery_hint": "Configure dem_path to point to a valid single-band elevation GeoTIFF.",
                },
            }

        stat = dem_path.stat()
        native_ok, native_mod, _ = self._run_native_probe()
        cache_key = (str(dem_path.resolve()), int(stat.st_mtime_ns), int(stat.st_size), native_ok)

        with self._lock:
            if self._dataset_cache_key == cache_key and self._dataset_cache_payload is not None:
                status_code, cached_payload = self._dataset_cache_payload
                # Preview availability/mtime is inexpensive to refresh on every request.
                return status_code, {**cached_payload, "preview": preview_info}

        try:
            with rasterio.Env(GDAL_PAM_ENABLED="NO"):
                dem = load_dem(dem_path)
        except (RasterioError, ValueError, OSError) as exc:
            return 500, {
                "available": False,
                "dataset_path": display_dem_path,
                "preview": preview_info,
                "error": {
                    "code": "dataset_unreadable",
                    "message": f"Failed to load GeoTIFF '{dem_path.name}' via load_dem(): {exc}",
                    "recovery_hint": "Verify dataset file integrity using python/acquire_lola_site04.py.",
                },
            }

        elev_stats_payload: dict[str, Any]
        if native_ok and native_mod is not None:
            try:
                res = native_mod.elevation_statistics(dem.elevation, dem.valid_mask)
                valid_count = int(res[0])
                total_cells = int(dem.elevation.size)
                elev_stats_payload = {
                    "available": True,
                    "source": "cpp23_elevation_statistics",
                    "total_cells": total_cells,
                    "valid_cells": valid_count,
                    "invalid_cells": total_cells - valid_count,
                    "minimum_m": float(res[1]) if valid_count else None,
                    "maximum_m": float(res[2]) if valid_count else None,
                    "mean_m": float(res[3]) if valid_count else None,
                    "variance_m2": float(res[4]) if valid_count else None,
                    "standard_deviation_m": float(res[5]) if valid_count else None,
                    "range_m": float(res[6]) if valid_count else None,
                }
            except Exception as exc:  # noqa: BLE001
                elev_stats_payload = {
                    "available": False,
                    "source": "cpp23_elevation_statistics",
                    "message": f"Native elevation_statistics execution failed: {exc}",
                }
        else:
            valid_count = int(dem.valid_mask.sum())
            total_cells = int(dem.elevation.size)
            elev_stats_payload = {
                "available": False,
                "source": "cpp23_elevation_statistics",
                "total_cells": total_cells,
                "valid_cells": valid_count,
                "invalid_cells": total_cells - valid_count,
                "message": "Native C++23 extension unavailable; raster metadata loaded without native statistics.",
            }

        acq = self._load_acquisition_metadata()
        official = acq.get("official_metadata", {}) if isinstance(acq, dict) else {}
        crs_obj = dem.crs
        linear_unit_name = crs_obj.linear_units if crs_obj is not None and crs_obj.is_projected else None
        is_north_up_unrotated = (
            dem.transform.b == 0.0
            and dem.transform.d == 0.0
            and dem.transform.a > 0.0
            and dem.transform.e < 0.0
        )

        payload: dict[str, Any] = {
            "available": True,
            "filename": dem_path.name,
            "dataset_path": display_dem_path,
            "file_size_bytes": int(stat.st_size),
            "acquisition_metadata": {
                "source": acq.get("source") if isinstance(acq, dict) else None,
                "product_title": acq.get("product_title") if isinstance(acq, dict) else None,
                "expected_sha256": acq.get("sha256") if isinstance(acq, dict) else None,
                "mission": official.get("mission"),
                "instrument": official.get("instrument"),
                "site": official.get("site"),
                "study_area": official.get("study_area"),
                "reference_frame": official.get("reference_frame"),
                "ephemeris": official.get("ephemeris"),
                "citation": acq.get("citation") if isinstance(acq, dict) else None,
            },
            "raster": {
                "width": dem.width,
                "height": dem.height,
                "total_cells": int(dem.elevation.size),
                "dtype": dem.elevation.dtype.name,
                "nodata": _format_nodata(dem.nodata),
                "unit": dem.unit,
                "scale": float(dem.scale),
                "offset": float(dem.offset),
                "compression": dem.compression,
                "block_shape": list(dem.block_shape),
                "mask_flags": list(dem.mask_flags),
                "area_or_point": dem.dataset_tags.get("", {}).get("AREA_OR_POINT"),
            },
            "spatial": {
                "is_projected": bool(crs_obj is not None and crs_obj.is_projected),
                "linear_units": linear_unit_name,
                "crs_wkt": crs_obj.to_wkt() if crs_obj is not None else None,
                "pixel_size_xy": [float(dem.pixel_size[0]), float(dem.pixel_size[1])],
                "bounds_left_bottom_right_top": [float(v) for v in dem.bounds],
                "affine_a_b_c_d_e_f": [float(v) for v in dem.transform[:6]],
                "is_north_up_unrotated": is_north_up_unrotated,
            },
            "elevation_statistics": elev_stats_payload,
            "layers": [
                {
                    "id": "site04_elevation_preview",
                    "name": "Elevation Preview",
                    "unit": "m",
                    "mode": "static_pregenerated",
                    "enabled": True,
                    "status": "Active Initial Output",
                },
                {
                    "id": "terrain_gradient",
                    "name": "Terrain Gradients (dz/dx, dz/dy)",
                    "unit": "m/m",
                    "mode": "deferred",
                    "enabled": False,
                    "status": "Step 02+",
                },
                {
                    "id": "terrain_slope",
                    "name": "Terrain Slope",
                    "unit": "deg",
                    "mode": "deferred",
                    "enabled": False,
                    "status": "Step 02+",
                },
                {
                    "id": "terrain_aspect",
                    "name": "Terrain Aspect (Grid Bearing)",
                    "unit": "deg",
                    "mode": "deferred",
                    "enabled": False,
                    "status": "Step 02+",
                },
                {
                    "id": "surface_roughness",
                    "name": "Detrended 3x3 RMS Roughness",
                    "unit": "m",
                    "mode": "deferred",
                    "enabled": False,
                    "status": "Step 02+",
                },
            ],
            "scientific_notes": [
                "Elevation band combines LOLA adjusted laser altimetry tracks with interpolated gap fill pixels.",
                "CRS tags inside the raw TIFF omit MOON_ME and DE421 identifiers, which come from NASA PGDA documentation.",
                "All live interactive controls, slope/aspect/roughness computation, and Engine 02-04 modules are disabled in Step 01.",
            ],
            "preview": preview_info,
        }

        with self._lock:
            self._dataset_cache_key = cache_key
            self._dataset_cache_payload = (200, payload)

        return 200, payload

    def get_preview_png(self) -> tuple[int, bytes, dict[str, Any] | None]:
        """Read the explicitly configured static Site04 elevation preview PNG safely."""
        preview_path = self.config.preview_path
        assert preview_path is not None
        display_path = _display_repo_path(preview_path, self.config.repo_root)
        if not preview_path.is_file():
            return (
                404,
                b"",
                {
                    "available": False,
                    "error": {
                        "code": "preview_not_found",
                        "message": f"Static preview image '{display_path}' is unavailable.",
                        "recovery_hint": "Restore outputs/maps/site04_elevation_preview.png or run output generation.",
                    },
                },
            )
        try:
            data = preview_path.read_bytes()
        except OSError as exc:
            return (
                500,
                b"",
                {
                    "available": False,
                    "error": {
                        "code": "preview_read_error",
                        "message": f"Failed to read static preview '{preview_path.name}': {exc}",
                        "recovery_hint": "Check file permissions on the outputs/maps directory.",
                    },
                },
            )
        return 200, data, None
