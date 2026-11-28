"""Reproducible scientific validation and performance benchmark suite for Engine 01."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pybind11
import pytest
import rasterio

ROOT = Path(__file__).resolve().parents[1]
_script_dir = str(Path(__file__).resolve().parent)
if os.environ.get("PYTHONPATH"):
    if _script_dir in sys.path:
        sys.path.remove(_script_dir)
        sys.path.append(_script_dir)
elif sys.version_info[:2] == (3, 15):
    _py315_pkg = ROOT / "cmake-build-py315/python"
    if _py315_pkg.is_dir():
        sys.path.insert(0, str(_py315_pkg))

from acquire_lola_site04 import RECORD, verify
from lunar_surface_mapping import (
    elevation_statistics,
    surface_roughness,
    terrain_aspect,
    terrain_gradient,
    terrain_slope,
)
from lunar_surface_mapping.raster import RasterDEM, load_dem
from lunar_surface_mapping.visualization import generate_terrain_outputs
from rasterio.crs import CRS
from rasterio.transform import from_origin


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("sullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _process_memory_bytes() -> tuple[int, int, int]:
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX), wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wt.HANDLE
    counters = _PROCESS_MEMORY_COUNTERS_EX()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize), int(counters.PrivateUsage)


def _system_info() -> dict[str, Any]:
    mem_status = _MEMORYSTATUSEX()
    mem_status.dwLength = ctypes.sizeof(mem_status)
    ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(mem_status))
    cpu_name = platform.processor()
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            text=True,
            timeout=5,
        ).strip()
        if out:
            cpu_name = out
    except Exception:
        pass
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": cpu_name,
        "logical_cpus": os.cpu_count(),
        "total_ram_gib": round(mem_status.ullTotalPhys / (1024**3), 2),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
        "proj": rasterio.__proj_version__,
        "matplotlib": matplotlib.__version__,
        "pybind11": pybind11.__version__,
        "pytest": pytest.__version__,
    }


def _make_synthetic_dem(rows: int, cols: int, dtype: type[np.floating] = np.float32) -> RasterDEM:
    dx, dy = 5.0, 5.0
    x = np.linspace(-1000.0, 1000.0, cols, dtype=np.float64)
    y = np.linspace(1000.0, -1000.0, rows, dtype=np.float64)
    xg, yg = np.meshgrid(x, y)
    elev = (0.15 * xg - 0.08 * yg + 40.0 * np.sin(xg / 120.0) * np.cos(yg / 120.0)).astype(dtype)
    mask = np.ones((rows, cols), dtype=bool)
    mask[::128, ::128] = False
    return RasterDEM(
        elevation=elev,
        valid_mask=mask,
        width=cols,
        height=rows,
        transform=from_origin(-1000.0, 1000.0, dx, dy),
        crs=CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m"),
        bounds=(-1000.0, 1000.0 - rows * dy, -1000.0 + cols * dx, 1000.0),
        pixel_size=(dx, dy),
        nodata=None,
        unit=None,
        scale=1.0,
        offset=0.0,
        description=None,
        dataset_tags={"": {"AREA_OR_POINT": "Area"}},
        band_tags={"": {}},
        block_shape=(rows, cols),
        compression=None,
        mask_flags=("all_valid",),
        color_interpretation="gray",
        overviews=[],
    )


def _numpy_elevation_stats(elev: np.ndarray, mask: np.ndarray) -> tuple[int, float, float, float, float, float, float]:
    valid = elev[mask & np.isfinite(elev)].astype(np.float64, copy=False)
    mn = float(valid.min())
    mx = float(valid.max())
    return (
        int(valid.size),
        mn,
        mx,
        float(valid.mean(dtype=np.float64)),
        float(valid.var(dtype=np.float64, ddof=0)),
        float(valid.std(dtype=np.float64, ddof=0)),
        mx - mn,
    )


def _numpy_gradient(elev: np.ndarray, mask: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = elev.shape
    fv = mask & np.isfinite(elev)
    iv = fv[1:-1, 1:-1] & fv[1:-1, :-2] & fv[1:-1, 2:] & fv[:-2, 1:-1] & fv[2:, 1:-1]
    z = elev.astype(np.float64, copy=False)
    with np.errstate(invalid="ignore", over="ignore"):
        gx = (z[1:-1, 2:] - z[1:-1, :-2]) / (2.0 * dx)
        gy = (z[:-2, 1:-1] - z[2:, 1:-1]) / (2.0 * dy)
    out_x = np.full((rows, cols), np.nan, dtype=np.float64)
    out_y = np.full((rows, cols), np.nan, dtype=np.float64)
    out_v = np.zeros((rows, cols), dtype=bool)
    out_v[1:-1, 1:-1] = iv
    out_x[1:-1, 1:-1] = np.where(iv, gx, np.nan)
    out_y[1:-1, 1:-1] = np.where(iv, gy, np.nan)
    return out_x, out_y, out_v


def _numpy_slope(gx: np.ndarray, gy: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eff = mask & np.isfinite(gx) & np.isfinite(gy)
    out = np.full(gx.shape, np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        ang = np.degrees(np.arctan(np.hypot(gx, gy)))
    out[eff] = np.minimum(90.0, ang[eff])
    return out, eff


def _numpy_aspect(gx: np.ndarray, gy: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eff = mask & np.isfinite(gx) & np.isfinite(gy) & ~((gx == 0.0) & (gy == 0.0))
    out = np.full(gx.shape, np.nan, dtype=np.float64)
    ang = np.degrees(np.arctan2(-gx[eff], -gy[eff]))
    ang = np.where(ang < 0.0, ang + 360.0, ang)
    ang = np.where((ang >= 360.0) | (ang == 0.0), 0.0, ang)
    out[eff] = ang
    return out, eff


def _numpy_roughness(elev: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = elev.shape
    fv = mask & np.isfinite(elev)
    wv = fv[:-2, :-2] & fv[:-2, 1:-1] & fv[:-2, 2:] & fv[1:-1, :-2] & fv[1:-1, 1:-1] & fv[1:-1, 2:] & fv[2:, :-2] & fv[2:, 1:-1] & fv[2:, 2:]
    z = elev.astype(np.float64, copy=False)
    zc = z[1:-1, 1:-1]
    diffs = [z[r0 : rows - 2 + r0 if r0 < 2 else None, c0 : cols - 2 + c0 if c0 < 2 else None] - zc for r0 in range(3) for c0 in range(3)]
    mean_d = sum(diffs) / 9.0
    ax = ((diffs[2] - diffs[0]) + (diffs[5] - diffs[3]) + (diffs[8] - diffs[6])) / 6.0
    ay = ((diffs[0] - diffs[6]) + (diffs[1] - diffs[7]) + (diffs[2] - diffs[8])) / 6.0
    ss = np.zeros_like(zc, dtype=np.float64)
    for r_off in (-1, 0, 1):
        for c_off in (-1, 0, 1):
            d = diffs[(r_off + 1) * 3 + (c_off + 1)]
            res = (d - mean_d) - c_off * ax + r_off * ay
            ss += res * res
    rms = np.sqrt(ss / 9.0)
    out_r = np.full((rows, cols), np.nan, dtype=np.float64)
    out_v = np.zeros((rows, cols), dtype=bool)
    out_v[1:-1, 1:-1] = wv
    out_r[1:-1, 1:-1] = np.where(wv, rms, np.nan)
    return out_r, out_v


def _measure(fn, *, reps: int = 5) -> dict[str, Any]:
    _ = fn()  # Warm-up
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
        del res
    tracemalloc.start()
    res = fn()
    cur_b, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del res
    s = sorted(times)
    return {
        "median_s": float(s[len(s) // 2]),
        "min_s": float(s[0]),
        "max_s": float(s[-1]),
        "traced_cur_bytes": int(cur_b),
        "traced_peak_bytes": int(peak_b),
    }


def _run_analytical_validation() -> dict[str, Any]:
    rows, cols = 25, 31
    dx, dy = 4.0, 6.0
    x = -100.0 + (np.arange(cols) + 0.5) * dx
    y = 200.0 - (np.arange(rows) + 0.5) * dy
    xg, yg = np.meshgrid(x, y)
    mask = np.ones((rows, cols), dtype=bool)
    results: dict[str, Any] = {}

    for dtype_name, dtype in [("float32", np.float32), ("float64", np.float64)]:
        plane = (0.35 * xg - 0.25 * yg + 120.0).astype(dtype)
        dem_p = RasterDEM(
            elevation=plane, valid_mask=mask, width=cols, height=rows,
            transform=from_origin(-100.0, 200.0, dx, dy),
            crs=CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m"),
            bounds=(-100.0, 200.0 - rows * dy, -100.0 + cols * dx, 200.0),
            pixel_size=(dx, dy), nodata=None, unit=None, scale=1.0, offset=0.0,
            description=None, dataset_tags={}, band_tags={}, block_shape=(rows, cols),
            compression=None, mask_flags=("all_valid",), color_interpretation="gray", overviews=[],
        )
        gp = terrain_gradient(dem_p)
        sp = terrain_slope(gp)
        ap = terrain_aspect(gp)
        rp = surface_roughness(dem_p)
        exp_slope = math.degrees(math.atan(math.hypot(0.35, -0.25)))
        exp_aspect = math.degrees(math.atan2(-0.35, 0.25)) % 360.0
        vp = gp.valid_mask

        parab = (0.004 * xg**2 - 0.002 * yg**2 + 0.001 * xg * yg).astype(dtype)
        dem_q = RasterDEM(
            elevation=parab, valid_mask=mask, width=cols, height=rows,
            transform=dem_p.transform, crs=dem_p.crs, bounds=dem_p.bounds,
            pixel_size=(dx, dy), nodata=None, unit=None, scale=1.0, offset=0.0,
            description=None, dataset_tags={}, band_tags={}, block_shape=(rows, cols),
            compression=None, mask_flags=("all_valid",), color_interpretation="gray", overviews=[],
        )
        gq = terrain_gradient(dem_q)
        sq = terrain_slope(gq)
        aq = terrain_aspect(gq)
        rq = surface_roughness(dem_q)
        ex_dx = 0.008 * xg + 0.001 * yg
        ex_dy = -0.004 * yg + 0.001 * xg
        ex_sq = np.degrees(np.arctan(np.hypot(ex_dx, ex_dy)))
        ex_aq = np.degrees(np.arctan2(-ex_dx, -ex_dy)) % 360.0
        ex_rq = math.sqrt((2.0 * (0.004 * dx**2) ** 2 + 2.0 * (-0.002 * dy**2) ** 2 + 4.0 * (0.001 * dx * dy) ** 2) / 9.0)
        vq = gq.valid_mask

        spike = np.zeros((7, 7), dtype=dtype)
        spike[3, 3] = 15.0
        spike_dem = RasterDEM(
            elevation=spike, valid_mask=np.ones((7, 7), dtype=bool), width=7, height=7,
            transform=dem_p.transform, crs=dem_p.crs, bounds=(-100.0, 200.0 - 7 * dy, -100.0 + 7 * dx, 200.0),
            pixel_size=(dx, dy), nodata=None, unit=None, scale=1.0, offset=0.0,
            description=None, dataset_tags={}, band_tags={}, block_shape=(7, 7),
            compression=None, mask_flags=("all_valid",), color_interpretation="gray", overviews=[],
        )
        r_spike = surface_roughness(spike_dem)
        exp_spike = math.sqrt(8.0) / 9.0 * 15.0

        results[dtype_name] = {
            "inclined_plane": {
                "dz_dx_max_abs": float(np.max(np.abs(gp.dz_dx[vp] - 0.35))),
                "dz_dy_max_abs": float(np.max(np.abs(gp.dz_dy[vp] - (-0.25)))),
                "slope_max_abs_deg": float(np.max(np.abs(sp.slope[vp] - exp_slope))),
                "aspect_max_circ_deg": float(np.max(np.abs(((ap.aspect[ap.valid_mask] - exp_aspect + 180.0) % 360.0) - 180.0))),
                "roughness_max_abs_m": float(np.max(np.abs(rp.roughness[rp.valid_mask]))),
            },
            "parabolic_surface": {
                "dz_dx_max_abs": float(np.max(np.abs(gq.dz_dx[vq] - ex_dx[vq]))),
                "dz_dy_max_abs": float(np.max(np.abs(gq.dz_dy[vq] - ex_dy[vq]))),
                "slope_max_abs_deg": float(np.max(np.abs(sq.slope[vq] - ex_sq[vq]))),
                "aspect_max_circ_deg": float(np.max(np.abs(((aq.aspect[aq.valid_mask] - ex_aq[aq.valid_mask] + 180.0) % 360.0) - 180.0))),
                "roughness_max_abs_m": float(np.max(np.abs(rq.roughness[rq.valid_mask] - ex_rq))),
            },
            "center_spike_15m": {
                "abs_err_m": float(abs(float(r_spike.roughness[3, 3]) - exp_spike)),
                "rel_err": float(abs(float(r_spike.roughness[3, 3]) - exp_spike) / exp_spike),
            },
        }
    return results


def main() -> None:
    sizes = [(256, 256), (512, 512), (1024, 1024), (2048, 2048), (3200, 3200)]
    scalability: list[dict[str, Any]] = []
    for rows, cols in sizes:
        n_cells = rows * cols
        dem = _make_synthetic_dem(rows, cols, dtype=np.float32)
        grad = terrain_gradient(dem)

        cpp_stats = _measure(lambda: elevation_statistics(dem.elevation, dem.valid_mask))
        np_stats = _measure(lambda: _numpy_elevation_stats(dem.elevation, dem.valid_mask))
        cpp_grad = _measure(lambda: terrain_gradient(dem))
        np_grad = _measure(lambda: _numpy_gradient(dem.elevation, dem.valid_mask, 5.0, 5.0))
        cpp_slope = _measure(lambda: terrain_slope(grad))
        np_slope = _measure(lambda: _numpy_slope(grad.dz_dx, grad.dz_dy, grad.valid_mask))
        cpp_aspect = _measure(lambda: terrain_aspect(grad))
        np_aspect = _measure(lambda: _numpy_aspect(grad.dz_dx, grad.dz_dy, grad.valid_mask))
        cpp_rough = _measure(lambda: surface_roughness(dem))
        np_rough = _measure(lambda: _numpy_roughness(dem.elevation, dem.valid_mask))

        for entry in (cpp_stats, np_stats, cpp_grad, np_grad, cpp_slope, np_slope, cpp_aspect, np_aspect, cpp_rough, np_rough):
            entry["throughput_mcells_per_s"] = round((n_cells / 1e6) / entry["median_s"], 3)

        scalability.append({
            "shape": [rows, cols],
            "cells": n_cells,
            "elevation_statistics": {"cpp": cpp_stats, "numpy": np_stats},
            "terrain_gradient": {"cpp": cpp_grad, "numpy": np_grad},
            "terrain_slope": {"cpp": cpp_slope, "numpy": np_slope},
            "terrain_aspect": {"cpp": cpp_aspect, "numpy": np_aspect},
            "surface_roughness": {"cpp": cpp_rough, "numpy": np_rough},
        })
        del grad, dem

    # Site04 end-to-end benchmarks.
    acq = json.loads(RECORD.read_text(encoding="utf-8"))
    dem_path = ROOT / "data/raw/lola" / acq["filename"]
    verify(dem_path, acq["size_bytes"], acq["sha256"])

    site04_dem = load_dem(dem_path)
    site04_grad = terrain_gradient(site04_dem)
    n_site04 = site04_dem.elevation.size

    s04_individual = {
        "elevation_statistics": {
            "cpp": _measure(lambda: elevation_statistics(site04_dem.elevation, site04_dem.valid_mask)),
            "numpy": _measure(lambda: _numpy_elevation_stats(site04_dem.elevation, site04_dem.valid_mask)),
        },
        "terrain_gradient": {
            "cpp": _measure(lambda: terrain_gradient(site04_dem)),
            "numpy": _measure(lambda: _numpy_gradient(site04_dem.elevation, site04_dem.valid_mask, 5.0, 5.0)),
        },
        "terrain_slope": {
            "cpp": _measure(lambda: terrain_slope(site04_grad)),
            "numpy": _measure(lambda: _numpy_slope(site04_grad.dz_dx, site04_grad.dz_dy, site04_grad.valid_mask)),
        },
        "terrain_aspect": {
            "cpp": _measure(lambda: terrain_aspect(site04_grad)),
            "numpy": _measure(lambda: _numpy_aspect(site04_grad.dz_dx, site04_grad.dz_dy, site04_grad.valid_mask)),
        },
        "surface_roughness": {
            "cpp": _measure(lambda: surface_roughness(site04_dem)),
            "numpy": _measure(lambda: _numpy_roughness(site04_dem.elevation, site04_dem.valid_mask)),
        },
    }
    for mod in s04_individual.values():
        for impl in mod.values():
            impl["throughput_mcells_per_s"] = round((n_site04 / 1e6) / impl["median_s"], 3)

    del site04_dem, site04_grad

    def _run_compute_pipeline():
        with rasterio.Env(GDAL_PAM_ENABLED="NO"):
            d = load_dem(dem_path)
        es = elevation_statistics(d.elevation, d.valid_mask)
        g = terrain_gradient(d)
        sl = terrain_slope(g)
        asp = terrain_aspect(g)
        rg = surface_roughness(d)
        ss = elevation_statistics(sl.slope, sl.valid_mask)
        rs = elevation_statistics(rg.roughness, rg.valid_mask)
        return d, es, g, sl, asp, rg, ss, rs

    m_before = _process_memory_bytes()
    s04_compute_pipeline = _measure(_run_compute_pipeline, reps=5)
    m_after_compute = _process_memory_bytes()
    s04_compute_pipeline["throughput_mcells_per_s"] = round((n_site04 / 1e6) / s04_compute_pipeline["median_s"], 3)
    s04_compute_pipeline["process_mem_before_mib"] = [round(v / 1024**2, 2) for v in m_before]
    s04_compute_pipeline["process_mem_after_mib"] = [round(v / 1024**2, 2) for v in m_after_compute]

    # Measure full scientific output pipeline (in isolated temporary output directory so outputs/ isn't churned unnecessarily, OR write to outputs/).
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        m_out_before = _process_memory_bytes()
        tracemalloc.start()
        t0 = time.perf_counter()
        products = generate_terrain_outputs(
            dem_path,
            output_root=tmp_root / "outputs",
            processed_dir=tmp_root / "processed",
            prefix="site04",
            dataset_label="LOLA Site04 (Shackleton Rim)",
            acquisition_record=acq,
        )
        out_elapsed = time.perf_counter() - t0
        out_cur, out_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        m_out_after = _process_memory_bytes()
        output_file_sizes = {
            "maps": {k: int(p.stat().st_size) for k, p in products.map_paths.items()},
            "plots": {k: int(p.stat().st_size) for k, p in products.plot_paths.items()},
            "geotiffs": {k: int(p.stat().st_size) for k, p in products.geotiff_paths.items()},
            "report": int(products.report_path.stat().st_size),
        }
        del products

    report = {
        "system_info": _system_info(),
        "analytical_validation": _run_analytical_validation(),
        "scalability_float32": scalability,
        "site04_individual_benchmarks": s04_individual,
        "site04_compute_pipeline": s04_compute_pipeline,
        "site04_output_pipeline": {
            "elapsed_s": float(out_elapsed),
            "traced_cur_mib": round(out_cur / 1024**2, 2),
            "traced_peak_mib": round(out_peak / 1024**2, 2),
            "process_mem_before_mib": [round(v / 1024**2, 2) for v in m_out_before],
            "process_mem_after_mib": [round(v / 1024**2, 2) for v in m_out_after],
            "output_file_sizes_bytes": output_file_sizes,
        },
    }

    out_path = ROOT / "outputs/statistics/engine01_benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path.relative_to(ROOT).as_posix()}")
    print(f"Compute pipeline median: {s04_compute_pipeline['median_s']:.3f} s ({s04_compute_pipeline['throughput_mcells_per_s']} Mcells/s)")
    print(f"Output pipeline elapsed: {out_elapsed:.3f} s; peak traced={out_peak / 1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
