"""Scientific visualization, GeoTIFF export, and statistical reporting for Lunar Surface Mapping."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.colors as mcolors
import numpy as np
import numpy.typing as npt
import rasterio
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from rasterio.enums import Compression

from . import (
    ElevationStatistics,
    SurfaceRoughness,
    TerrainAspect,
    TerrainGradient,
    TerrainSlope,
    elevation_statistics,
    surface_roughness,
    terrain_aspect,
    terrain_gradient,
    terrain_slope,
)
from .raster import RasterDEM, load_dem

_PERCENTILES: tuple[tuple[str, float], ...] = (
    ("p01", 1.0),
    ("p05", 5.0),
    ("p10", 10.0),
    ("p25", 25.0),
    ("p50", 50.0),
    ("p75", 75.0),
    ("p90", 90.0),
    ("p95", 95.0),
    ("p99", 99.0),
    ("p99_9", 99.9),
)

_ASPECT_SECTORS: tuple[str, ...] = (
    "+Y (0 deg)",
    "+X,+Y (45 deg)",
    "+X (90 deg)",
    "+X,-Y (135 deg)",
    "-Y (180 deg)",
    "-X,-Y (225 deg)",
    "-X (270 deg)",
    "-X,+Y (315 deg)",
)

SCIENTIFIC_LIMITATIONS: tuple[str, ...] = (
    "The elevation dataset contains interpolated LOLA observations; interpolated pixels cannot be distinguished from direct laser returns using the elevation band alone.",
    "The slope and aspect calculations are relative to projected horizontal coordinates (metres), not spherical surface coordinates.",
    "Aspect represents downhill bearing relative to projected grid axes (0 deg = +Y, 90 deg = +X, 180 deg = -Y, 270 deg = -X) and does not represent true geographic north.",
    "Surface roughness represents detrended root-mean-square residuals relative to a local plane within a fixed 3 x 3 neighbourhood.",
    "None of these outputs independently establishes landing safety, trafficability, or detects individual boulders or sub-pixel hazards.",
)

_INVALID_COLOR = "#525252"


@dataclass(slots=True)
class TerrainProducts:
    """Computed terrain grids, summaries, and generated output artifact paths."""

    dem: RasterDEM
    gradient: TerrainGradient
    slope: TerrainSlope
    aspect: TerrainAspect
    roughness: SurfaceRoughness
    report: dict[str, Any]
    map_paths: dict[str, Path]
    plot_paths: dict[str, Path]
    geotiff_paths: dict[str, Path]
    report_path: Path


def _sanitize_masked_array(
    values: npt.NDArray[np.floating],
    valid_mask: npt.NDArray[np.bool_],
    *,
    dtype: npt.DTypeLike | None = None,
) -> npt.NDArray[np.floating]:
    """Return values with all invalid or non-finite cells normalized to NaN."""
    if np.array_equal(np.isfinite(values), valid_mask) and not np.isinf(values).any():
        return np.asarray(values, dtype=dtype) if dtype is not None else np.asarray(values)
    sanitized = np.where(valid_mask & np.isfinite(values), values, np.nan)
    return sanitized.astype(dtype, copy=False) if dtype is not None else sanitized


def _circular_angles_from_components(
    sin_vals: Any,
    cos_vals: Any,
    valid_mask: npt.NDArray[np.bool_] | bool = True,
    *,
    zero_tol: float = 1e-12,
) -> tuple[Any, Any]:
    """Resolve circular mean degrees [0, 360), returning NaN when opposing vectors cancel."""
    r_bar = np.hypot(sin_vals, cos_vals)
    eff_valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(r_bar) & (r_bar > zero_tol)
    ang = np.degrees(np.arctan2(sin_vals, cos_vals)) % 360.0
    ang = np.where((ang >= 360.0) | (ang == 0.0), 0.0, ang)
    return np.where(eff_valid, ang, np.nan), r_bar


def _format_stats_summary(
    values: npt.NDArray[np.float32] | npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    *,
    stats: ElevationStatistics | None = None,
) -> dict[str, Any]:
    """Compute scalar statistics and percentiles without copying invalid cells."""
    total_cells = int(values.size)
    if total_cells == 0:
        return {
            "total_cells": 0,
            "valid_cells": 0,
            "invalid_cells": 0,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "population_variance": None,
            "population_stddev": None,
            "range": None,
            "percentiles": {key: None for key, _ in _PERCENTILES},
        }

    computed = stats if stats is not None else elevation_statistics(values, valid_mask)
    valid_count = int(computed.valid_count)
    invalid_count = total_cells - valid_count
    if valid_count == 0:
        return {
            "total_cells": total_cells,
            "valid_cells": 0,
            "invalid_cells": invalid_count,
            "minimum": None,
            "maximum": None,
            "mean": None,
            "population_variance": None,
            "population_stddev": None,
            "range": None,
            "percentiles": {key: None for key, _ in _PERCENTILES},
        }

    if valid_count == total_cells and np.isfinite(values).all():
        valid_sample = values.ravel()
    else:
        valid_sample = values[valid_mask & np.isfinite(values)]
    pct_values = np.percentile(valid_sample, [q for _, q in _PERCENTILES])
    percentiles = {key: float(val) for (key, _), val in zip(_PERCENTILES, pct_values, strict=True)}
    return {
        "total_cells": total_cells,
        "valid_cells": valid_count,
        "invalid_cells": invalid_count,
        "minimum": float(computed.minimum),
        "maximum": float(computed.maximum),
        "mean": float(computed.mean),
        "population_variance": float(computed.variance),
        "population_stddev": float(computed.standard_deviation),
        "range": float(computed.range),
        "percentiles": percentiles,
    }


def _compute_aspect_summary(
    aspect: npt.NDArray[np.float64],
    aspect_valid: npt.NDArray[np.bool_],
    gradient: TerrainGradient,
) -> dict[str, Any]:
    """Summarize circular aspect distribution, flat cells, and 8 projected compass sectors."""
    total_cells = int(aspect.size)
    eff_mask = aspect_valid & np.isfinite(aspect)
    valid_count = int(eff_mask.sum()) if total_cells > 0 else 0
    invalid_count = total_cells - valid_count
    flat_among_valid_grad = (
        int(((gradient.dz_dx == 0.0) & (gradient.dz_dy == 0.0) & gradient.valid_mask).sum())
        if total_cells > 0
        else 0
    )

    if valid_count == 0:
        return {
            "total_cells": total_cells,
            "valid_cells": 0,
            "invalid_cells": invalid_count,
            "flat_valid_gradient_cells": flat_among_valid_grad,
            "circular_mean_deg": None,
            "mean_resultant_length": None,
            "sector_counts": {name: 0 for name in _ASPECT_SECTORS},
            "sector_percentages": {name: 0.0 for name in _ASPECT_SECTORS},
        }

    valid_angles = aspect[eff_mask]
    sector_idx = (((valid_angles + 22.5) % 360.0) // 45.0).astype(np.int64) % 8
    counts = np.bincount(sector_idx, minlength=8)

    radians = np.deg2rad(valid_angles)
    mean_sin = float(np.sin(radians).mean(dtype=np.float64))
    mean_cos = float(np.cos(radians).mean(dtype=np.float64))
    circ_mean_arr, r_bar_arr = _circular_angles_from_components(mean_sin, mean_cos)
    r_bar = float(r_bar_arr)
    circ_mean = None if np.isnan(circ_mean_arr) else float(circ_mean_arr)

    return {
        "total_cells": total_cells,
        "valid_cells": valid_count,
        "invalid_cells": invalid_count,
        "flat_valid_gradient_cells": flat_among_valid_grad,
        "circular_mean_deg": circ_mean,
        "mean_resultant_length": r_bar,
        "sector_counts": {name: int(c) for name, c in zip(_ASPECT_SECTORS, counts, strict=True)},
        "sector_percentages": {
            name: float(100.0 * int(c) / valid_count) for name, c in zip(_ASPECT_SECTORS, counts, strict=True)
        },
    }


def _display_view_and_extent_km(
    values: npt.NDArray[np.floating],
    valid_mask: npt.NDArray[np.bool_],
    dem: RasterDEM,
    max_plot_dim: int = 1600,
    *,
    is_cyclic_aspect: bool = False,
) -> tuple[npt.NDArray[np.float64], tuple[float, float, float, float], int]:
    """Return a block-aligned display array (NaN where invalid) and exact extent in km.

    For rasters exceeding ``max_plot_dim``, anti-aliased block aggregation keeps pixel
    centres aligned with the coarse grid, preserves invalid edges across all four sides
    conservatively (a block is valid only if all fine cells in it are valid), and uses
    circular block averaging for angular aspect.
    """
    if dem.height == 0 or dem.width == 0:
        raise ValueError("cannot render map for an empty raster")
    if max_plot_dim < 1:
        raise ValueError("max_plot_dim must be >= 1")

    left_km = float(dem.transform.c) / 1000.0
    top_km = float(dem.transform.f) / 1000.0
    right_km = float(dem.transform.c + dem.width * dem.transform.a) / 1000.0
    bottom_km = float(dem.transform.f + dem.height * dem.transform.e) / 1000.0
    extent_km = (left_km, right_km, bottom_km, top_km)

    step = max(1, math.ceil(max(dem.height, dem.width) / max_plot_dim))
    if step == 1:
        return _sanitize_masked_array(values, valid_mask), extent_km, 1

    eff_valid = valid_mask & np.isfinite(values)
    if dem.height % step == 0 and dem.width % step == 0:
        out_h = dem.height // step
        out_w = dem.width // step
        block_valid = eff_valid.reshape(out_h, step, out_w, step).all(axis=(1, 3))
        display = np.full((out_h, out_w), np.nan, dtype=np.float64)
        chunk_rows = 256
        for r0 in range(0, out_h, chunk_rows):
            r1 = min(out_h, r0 + chunk_rows)
            sr0, sr1 = r0 * step, r1 * step
            chunk_vals = values[sr0:sr1, :].astype(np.float64, copy=False)
            chunk_mask = block_valid[r0:r1, :]
            if not chunk_mask.any():
                continue
            with np.errstate(invalid="ignore"):
                if is_cyclic_aspect:
                    rad = np.deg2rad(np.where(eff_valid[sr0:sr1, :], chunk_vals, 0.0))
                    s = np.sin(rad).reshape(r1 - r0, step, out_w, step).mean(axis=(1, 3))
                    c = np.cos(rad).reshape(r1 - r0, step, out_w, step).mean(axis=(1, 3))
                    display[r0:r1, :], _ = _circular_angles_from_components(s, c, chunk_mask)
                else:
                    clean = np.where(eff_valid[sr0:sr1, :], chunk_vals, 0.0)
                    blk_mean = clean.reshape(r1 - r0, step, out_w, step).mean(axis=(1, 3))
                    display[r0:r1, :] = np.where(chunk_mask, blk_mean, np.nan)
        return display, extent_km, step

    # Non-divisible oversized grids: bin-edge reduceat preserves exact bounds and all edges.
    out_h = min(dem.height, max_plot_dim)
    out_w = min(dem.width, max_plot_dim)
    r_edges = (np.arange(out_h) * dem.height) // out_h
    c_edges = (np.arange(out_w) * dem.width) // out_w
    r_counts = np.diff(np.append(r_edges, dem.height))
    c_counts = np.diff(np.append(c_edges, dem.width))
    area = np.outer(r_counts, c_counts).astype(np.float64)
    block_valid = np.logical_and.reduceat(
        np.logical_and.reduceat(eff_valid, r_edges, axis=0), c_edges, axis=1
    )
    if is_cyclic_aspect:
        rad = np.deg2rad(np.where(eff_valid, values, 0.0))
        s = np.add.reduceat(np.add.reduceat(np.sin(rad), r_edges, axis=0), c_edges, axis=1) / area
        c = np.add.reduceat(np.add.reduceat(np.cos(rad), r_edges, axis=0), c_edges, axis=1) / area
        display_asp, _ = _circular_angles_from_components(s, c, block_valid)
        return display_asp, extent_km, step
    clean = np.where(eff_valid, values.astype(np.float64, copy=False), 0.0)
    blk_mean = np.add.reduceat(np.add.reduceat(clean, r_edges, axis=0), c_edges, axis=1) / area
    return np.where(block_valid, blk_mean, np.nan), extent_km, step


def _colormap_with_bad(name: str) -> mcolors.Colormap:
    return matplotlib.colormaps[name].with_extremes(bad=_INVALID_COLOR)


def _draw_map_axis(
    ax: Any,
    fig: Figure,
    display: npt.NDArray[np.floating],
    extent_km: tuple[float, float, float, float],
    *,
    title: str,
    cbar_label: str,
    cmap_name: str,
    vmin: float | None = None,
    vmax: float | None = None,
    clip_upper_percentile: float | None = None,
    is_cyclic_aspect: bool = False,
    invalid_label: str = "Invalid / masked (NaN)",
) -> None:
    cmap = _colormap_with_bad(cmap_name)
    finite_mask = np.isfinite(display)
    extend = "neither"
    if vmin is None or vmax is None:
        if finite_mask.any():
            lo = float(np.nanmin(display)) if vmin is None else vmin
            if vmax is not None:
                hi = vmax
            elif clip_upper_percentile is not None:
                raw_max = float(np.nanmax(display))
                hi = float(np.nanpercentile(display, clip_upper_percentile))
                if hi <= lo:
                    hi = raw_max
                elif hi < raw_max:
                    extend = "max"
            else:
                hi = float(np.nanmax(display))
            if lo == hi:
                hi = lo + 1.0
        else:
            lo, hi = (0.0, 360.0) if is_cyclic_aspect else (0.0, 1.0)
    else:
        lo, hi = vmin, vmax

    im = ax.imshow(
        display,
        extent=extent_km,
        origin="upper",
        cmap=cmap,
        vmin=lo,
        vmax=hi,
        interpolation="nearest",
    )
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10, pad=8)
    ax.set_xlabel("Projected X (km)", fontsize=9)
    ax.set_ylabel("Projected Y (km)", fontsize=9)
    ax.tick_params(labelsize=8)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, extend=extend)
    cbar.set_label(cbar_label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    if is_cyclic_aspect:
        cbar.set_ticks([0, 90, 180, 270, 360])
        cbar.set_ticklabels(["0° (+Y)", "90° (+X)", "180° (-Y)", "270° (-X)", "360° (+Y)"])

    if not finite_mask.all():
        ax.legend(
            handles=[Patch(facecolor=_INVALID_COLOR, edgecolor="black", linewidth=0.5, label=invalid_label)],
            loc="lower right",
            fontsize=7.5,
            framealpha=0.88,
        )


def _save_figure(fig: Figure, path: Path, dpi: int = 180) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=dpi, format="png")
    return path


def render_single_map(
    values: npt.NDArray[np.floating],
    valid_mask: npt.NDArray[np.bool_],
    dem: RasterDEM,
    output_path: Path,
    *,
    title: str,
    cbar_label: str,
    cmap_name: str,
    dataset_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
    clip_upper_percentile: float | None = None,
    is_cyclic_aspect: bool = False,
    invalid_label: str = "Invalid / masked (NaN)",
) -> Path:
    """Render and save a georeferenced 2D terrain map without requiring a GUI display."""
    display, extent_km, step = _display_view_and_extent_km(
        values, valid_mask, dem, is_cyclic_aspect=is_cyclic_aspect
    )
    fig = Figure(figsize=(7.6, 6.4), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    dx, dy = dem.pixel_size
    display_note = (
        f"full {dx:g} m × {dy:g} m grid"
        if step == 1
        else f"{step}×{step} block display ({dx * step:g} m); full {dx:g} m analysis"
    )
    subtitle = f"{dataset_label} | {display_note}"
    _draw_map_axis(
        ax,
        fig,
        display,
        extent_km,
        title=f"{title}\n{subtitle}",
        cbar_label=cbar_label,
        cmap_name=cmap_name,
        vmin=vmin,
        vmax=vmax,
        clip_upper_percentile=clip_upper_percentile,
        is_cyclic_aspect=is_cyclic_aspect,
        invalid_label=invalid_label,
    )
    return _save_figure(fig, output_path, dpi=180)


def render_four_panel_overview(
    dem: RasterDEM,
    slope: TerrainSlope,
    aspect: TerrainAspect,
    roughness: SurfaceRoughness,
    output_path: Path,
    *,
    dataset_label: str,
) -> Path:
    """Render the combined four-panel terrain analysis figure."""
    fig = Figure(figsize=(14.0, 12.2), constrained_layout=True)
    dx, dy = dem.pixel_size
    fig.suptitle(
        f"{dataset_label} — Terrain Analysis Overview ({dx:g} m × {dy:g} m projected grid, MOON_ME)",
        fontsize=12.5,
        fontweight="bold",
    )

    panels = [
        (
            dem.elevation,
            dem.valid_mask,
            "Elevation (m)",
            "Elevation (m)",
            "viridis",
            None,
            None,
            None,
            False,
            "Invalid / NoData (NaN)",
        ),
        (
            slope.slope,
            slope.valid_mask,
            "Slope (degrees)",
            "Slope (deg)",
            "inferno",
            0.0,
            None,
            None,
            False,
            "Boundary / invalid (NaN)",
        ),
        (
            aspect.aspect,
            aspect.valid_mask,
            "Aspect (downhill projected grid bearing)",
            "Projected Aspect (deg)",
            "hsv",
            0.0,
            360.0,
            None,
            True,
            "Flat / boundary / invalid (NaN)",
        ),
        (
            roughness.roughness,
            roughness.valid_mask,
            "Detrended 3×3 RMS Surface Roughness (m, P99 stretch)",
            "RMS Roughness (m)",
            "magma",
            0.0,
            None,
            99.0,
            False,
            "Boundary / invalid (NaN)",
        ),
    ]

    for idx, (arr, mask, title, cbar_label, cmap_name, vmin, vmax, clip_pct, cyclic, inv_lbl) in enumerate(
        panels, start=1
    ):
        ax = fig.add_subplot(2, 2, idx)
        display, extent_km, step = _display_view_and_extent_km(
            arr, mask, dem, is_cyclic_aspect=cyclic
        )
        if idx == 1 and step > 1:
            fig.suptitle(
                f"{dataset_label} — Terrain Analysis Overview "
                f"(display: {step}×{step} block mean; analysis/GeoTIFFs: full {dx:g} m × {dy:g} m, MOON_ME)",
                fontsize=12.0,
                fontweight="bold",
            )
        _draw_map_axis(
            ax,
            fig,
            display,
            extent_km,
            title=title,
            cbar_label=cbar_label,
            cmap_name=cmap_name,
            vmin=vmin,
            vmax=vmax,
            clip_upper_percentile=clip_pct,
            is_cyclic_aspect=cyclic,
            invalid_label=inv_lbl,
        )
    return _save_figure(fig, output_path, dpi=180)


def render_histogram_plot(
    values: npt.NDArray[np.floating],
    valid_mask: npt.NDArray[np.bool_],
    summary: dict[str, Any],
    output_path: Path,
    *,
    title: str,
    xlabel: str,
    color: str,
    bins: int = 60,
    log_y: bool = False,
) -> Path:
    """Render and save a distribution histogram from valid samples."""
    fig = Figure(figsize=(8.0, 5.0), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_ylabel("Cell count" + (" (log scale)" if log_y else ""), fontsize=9.5)

    valid_count = int(summary["valid_cells"])
    if valid_count == 0 or values.size == 0:
        ax.text(0.5, 0.5, "No valid cells available", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        return _save_figure(fig, output_path, dpi=180)

    if valid_count == values.size and np.isfinite(values).all():
        sample = values.ravel()
    else:
        sample = values[valid_mask & np.isfinite(values)]
    counts, edges = np.histogram(sample, bins=bins)
    widths = np.diff(edges)
    ax.bar(edges[:-1], counts, width=widths, align="edge", color=color, edgecolor="#222222", linewidth=0.35, alpha=0.88)
    if log_y:
        ax.set_yscale("log")
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 2.5)
    else:
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.18)

    mean_val = summary["mean"]
    median_val = summary["percentiles"]["p50"]
    if mean_val is not None:
        ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=1.4, label=f"Mean = {mean_val:.3f}")
    if median_val is not None:
        ax.axvline(median_val, color="#1f77b4", linestyle="-.", linewidth=1.4, label=f"Median = {median_val:.3f}")

    info = (
        f"Valid cells: {valid_count:,}\n"
        f"Min / Max: {summary['minimum']:.3f} / {summary['maximum']:.3f}\n"
        f"Std. dev.: {summary['population_stddev']:.3f}"
    )
    ax.text(
        0.97,
        0.95,
        info,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#bbbbbb"},
    )
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.45)
    return _save_figure(fig, output_path, dpi=180)


def render_circular_aspect_plot(
    aspect: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    aspect_summary: dict[str, Any],
    output_path: Path,
    *,
    title: str,
    num_bins: int = 36,
) -> Path:
    """Render a polar rose plot matching the projected grid bearing convention."""
    fig = Figure(figsize=(7.2, 6.6), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1, projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["0° (+Y)", "45°", "90° (+X)", "135°", "180° (−Y)", "225°", "270° (−X)", "315°"], fontsize=8.5)
    ax.set_title(f"{title}\nDownhill direction relative to projected grid axes (not geographic north)", fontsize=10.5, pad=14)

    valid_count = int(aspect_summary["valid_cells"])
    if valid_count == 0 or aspect.size == 0:
        ax.text(0.5, 0.5, "No valid non-flat cells", ha="center", va="center", transform=ax.transAxes)
        return _save_figure(fig, output_path, dpi=180)

    valid_angles = aspect[valid_mask]
    counts, edges_deg = np.histogram(valid_angles, bins=num_bins, range=(0.0, 360.0))
    pct = 100.0 * counts / valid_count
    centers_deg = 0.5 * (edges_deg[:-1] + edges_deg[1:])
    centers_rad = np.deg2rad(centers_deg)
    width_rad = math.radians(360.0 / num_bins)
    hsv_cmap = matplotlib.colormaps["hsv"]
    colors = [hsv_cmap(angle / 360.0) for angle in centers_deg]

    ax.bar(centers_rad, pct, width=width_rad, bottom=0.0, color=colors, edgecolor="#222222", linewidth=0.45, alpha=0.88)
    ax.set_rlabel_position(22.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.tick_params(axis="y", labelsize=8)

    circ_mean = aspect_summary["circular_mean_deg"]
    r_bar = aspect_summary["mean_resultant_length"]
    if r_bar is not None:
        if circ_mean is not None:
            max_pct = float(np.max(pct)) if pct.size else 1.0
            arrow_len = max_pct * min(1.0, max(0.25, r_bar))
            ax.annotate(
                "",
                xy=(math.radians(circ_mean), arrow_len),
                xytext=(0.0, 0.0),
                arrowprops={"arrowstyle": "->", "color": "black", "lw": 2.0},
            )
            mean_label = f"{circ_mean:.2f}°"
        else:
            mean_label = "undefined (R̄ ≈ 0)"
        summary_text = (
            f"Valid non-flat: {valid_count:,}\n"
            f"Flat valid grad: {aspect_summary['flat_valid_gradient_cells']:,}\n"
            f"Circular mean: {mean_label}\n"
            f"Resultant R̄: {r_bar:.4f}"
        )
        fig.text(
            0.02,
            0.02,
            summary_text,
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.92, "edgecolor": "#bbbbbb"},
        )
    return _save_figure(fig, output_path, dpi=180)


def export_geotiff(
    values: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    dem: RasterDEM,
    output_path: Path,
    *,
    unit: str,
    description: str,
    band_tags: dict[str, str] | None = None,
    dataset_tags: dict[str, str] | None = None,
) -> Path:
    """Export a float64 terrain layer as a georeferenced GeoTIFF with NaN NoData."""
    if values.shape != valid_mask.shape:
        raise ValueError("values and valid_mask must have the same shape")
    if values.ndim != 2:
        raise ValueError("exported GeoTIFF array must be two-dimensional")
    height, width = values.shape
    if height == 0 or width == 0:
        raise ValueError("cannot export an empty raster to GeoTIFF")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_masked_array(values, valid_mask, dtype=np.float64)

    merged_dataset_tags = {
        "AREA_OR_POINT": dem.dataset_tags.get("", {}).get("AREA_OR_POINT", "Area"),
        "LUNAR_REFERENCE_FRAME": "MOON_ME",
        "EPHEMERIS": "DE421",
    }
    if dataset_tags:
        merged_dataset_tags.update(dataset_tags)

    creation_options: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float64",
        "crs": dem.crs,
        "transform": dem.transform,
        "nodata": math.nan,
        "compress": Compression.deflate.name,
    }
    if width >= 256 and height >= 256:
        creation_options.update({"tiled": True, "blockxsize": 256, "blockysize": 256})

    with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(output_path, "w", **creation_options) as dst:
        dst.write(payload, 1)
        dst.set_band_unit(1, unit)
        dst.set_band_description(1, description)
        dst.update_tags(**merged_dataset_tags)
        if band_tags:
            dst.update_tags(1, **band_tags)
    return output_path


def verify_geotiff(
    geotiff_path: Path,
    expected_values: npt.NDArray[np.float64],
    expected_mask: npt.NDArray[np.bool_],
    source_dem: RasterDEM,
    *,
    expected_unit: str,
    expected_description: str,
) -> dict[str, Any]:
    """Read back an exported GeoTIFF via load_dem() and verify values, masks, and metadata."""
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        readback = load_dem(geotiff_path)

    if readback.elevation.shape != expected_values.shape:
        raise AssertionError(f"{geotiff_path.name}: shape mismatch {readback.elevation.shape} != {expected_values.shape}")
    if readback.width != source_dem.width or readback.height != source_dem.height:
        raise AssertionError(f"{geotiff_path.name}: dimension mismatch")
    if readback.crs != source_dem.crs:
        raise AssertionError(f"{geotiff_path.name}: CRS mismatch")
    if readback.transform != source_dem.transform:
        raise AssertionError(f"{geotiff_path.name}: transform mismatch")
    if readback.bounds != source_dem.bounds:
        raise AssertionError(f"{geotiff_path.name}: bounds mismatch")
    if readback.nodata is None or not math.isnan(readback.nodata):
        raise AssertionError(f"{geotiff_path.name}: expected NaN nodata, got {readback.nodata!r}")
    if readback.unit != expected_unit:
        raise AssertionError(f"{geotiff_path.name}: unit mismatch {readback.unit!r} != {expected_unit!r}")
    if readback.description != expected_description:
        raise AssertionError(f"{geotiff_path.name}: description mismatch")
    if not np.array_equal(readback.valid_mask, expected_mask):
        raise AssertionError(f"{geotiff_path.name}: valid_mask mismatch")
    if expected_mask.any() and not np.array_equal(readback.elevation[expected_mask], expected_values[expected_mask]):
        raise AssertionError(f"{geotiff_path.name}: valid sample values differ")
    if not np.all(np.isnan(readback.elevation[~expected_mask])):
        raise AssertionError(f"{geotiff_path.name}: invalid samples are not NaN")

    return {
        "file": geotiff_path.name,
        "bytes": int(geotiff_path.stat().st_size),
        "dtype": readback.elevation.dtype.name,
        "unit": readback.unit,
        "valid_cells": int(readback.valid_mask.sum()),
        "verified_exact": True,
    }


def _file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _default_base_dir(dem_path: Path) -> Path:
    """Resolve default output root from a DEM path without crashing on shallow paths."""
    resolved = dem_path.resolve()
    return resolved.parents[2] if len(resolved.parents) > 2 else resolved.parent


def generate_terrain_outputs(
    dem_path: str | Path,
    *,
    output_root: str | Path | None = None,
    processed_dir: str | Path | None = None,
    prefix: str = "site04",
    dataset_label: str = "LOLA Site04 (Shackleton Rim)",
    acquisition_record: dict[str, Any] | None = None,
) -> TerrainProducts:
    """Run the full Engine 01 terrain pipeline, export GeoTIFFs, render figures, and write JSON report."""
    dem_path = Path(dem_path)
    base_dir = _default_base_dir(dem_path) if (output_root is None or processed_dir is None) else dem_path.parent
    root = Path(output_root) if output_root is not None else base_dir / "outputs"
    proc_dir = Path(processed_dir) if processed_dir is not None else base_dir / "data/processed"
    maps_dir = root / "maps"
    plots_dir = root / "plots"
    stats_dir = root / "statistics"

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    with rasterio.Env(GDAL_PAM_ENABLED="NO"):
        dem = load_dem(dem_path)
    timings["load_dem_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    elev_stats = elevation_statistics(dem.elevation, dem.valid_mask)
    timings["elevation_statistics_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    grad = terrain_gradient(dem)
    timings["terrain_gradient_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    slope = terrain_slope(grad)
    timings["terrain_slope_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    aspect = terrain_aspect(grad)
    timings["terrain_aspect_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    roughness = surface_roughness(dem)
    timings["surface_roughness_s"] = time.perf_counter() - t0

    # Summaries and statistical reports.
    t0 = time.perf_counter()
    elev_summary = _format_stats_summary(dem.elevation, dem.valid_mask, stats=elev_stats)
    dx_summary = _format_stats_summary(grad.dz_dx, grad.valid_mask)
    dy_summary = _format_stats_summary(grad.dz_dy, grad.valid_mask)
    slope_summary = _format_stats_summary(slope.slope, slope.valid_mask)
    rough_summary = _format_stats_summary(roughness.roughness, roughness.valid_mask)
    aspect_summary = _compute_aspect_summary(aspect.aspect, aspect.valid_mask, grad)
    timings["statistics_aggregation_s"] = time.perf_counter() - t0

    # Render scientific maps.
    t0 = time.perf_counter()
    map_paths = {
        "elevation_map": render_single_map(
            dem.elevation,
            dem.valid_mask,
            dem,
            maps_dir / f"{prefix}_elevation_map.png",
            title="Surface Elevation",
            cbar_label="Elevation (m)",
            cmap_name="viridis",
            dataset_label=dataset_label,
            invalid_label="Invalid / NoData (NaN)",
        ),
        "slope_map": render_single_map(
            slope.slope,
            slope.valid_mask,
            dem,
            maps_dir / f"{prefix}_slope_map.png",
            title="Terrain Slope",
            cbar_label="Slope (deg)",
            cmap_name="inferno",
            dataset_label=dataset_label,
            vmin=0.0,
            invalid_label="Boundary / invalid (NaN)",
        ),
        "aspect_map": render_single_map(
            aspect.aspect,
            aspect.valid_mask,
            dem,
            maps_dir / f"{prefix}_aspect_map.png",
            title="Terrain Aspect (Projected Grid Bearing; Not Geographic North)",
            cbar_label="Projected Aspect (deg)",
            cmap_name="hsv",
            dataset_label=dataset_label,
            vmin=0.0,
            vmax=360.0,
            is_cyclic_aspect=True,
            invalid_label="Flat / boundary / invalid (NaN)",
        ),
        "roughness_map": render_single_map(
            roughness.roughness,
            roughness.valid_mask,
            dem,
            maps_dir / f"{prefix}_roughness_map.png",
            title="Detrended 3×3 RMS Surface Roughness (P99 colour stretch)",
            cbar_label="RMS Roughness (m)",
            cmap_name="magma",
            dataset_label=dataset_label,
            vmin=0.0,
            clip_upper_percentile=99.0,
            invalid_label="Boundary / invalid (NaN)",
        ),
        "terrain_overview": render_four_panel_overview(
            dem,
            slope,
            aspect,
            roughness,
            maps_dir / f"{prefix}_terrain_overview.png",
            dataset_label=dataset_label,
        ),
    }
    timings["maps_s"] = time.perf_counter() - t0

    # Render statistical plots.
    t0 = time.perf_counter()
    plot_paths = {
        "elevation_histogram": render_histogram_plot(
            dem.elevation,
            dem.valid_mask,
            elev_summary,
            plots_dir / f"{prefix}_elevation_histogram.png",
            title=f"{dataset_label} — Elevation Distribution",
            xlabel="Elevation (m)",
            color="#2b8cbe",
        ),
        "slope_histogram": render_histogram_plot(
            slope.slope,
            slope.valid_mask,
            slope_summary,
            plots_dir / f"{prefix}_slope_histogram.png",
            title=f"{dataset_label} — Slope Distribution",
            xlabel="Slope (degrees)",
            color="#e34a33",
        ),
        "roughness_histogram": render_histogram_plot(
            roughness.roughness,
            roughness.valid_mask,
            rough_summary,
            plots_dir / f"{prefix}_roughness_histogram.png",
            title=f"{dataset_label} — Detrended 3×3 RMS Roughness Distribution",
            xlabel="RMS Roughness (m)",
            color="#8856a7",
            log_y=True,
        ),
        "aspect_circular_plot": render_circular_aspect_plot(
            aspect.aspect,
            aspect.valid_mask,
            aspect_summary,
            plots_dir / f"{prefix}_aspect_circular_plot.png",
            title=f"{dataset_label} — Circular Aspect Distribution",
        ),
    }
    timings["plots_s"] = time.perf_counter() - t0

    # Export and verify georeferenced GeoTIFF products.
    t0 = time.perf_counter()
    geotiff_specs = [
        ("dz_dx", grad.dz_dx, grad.valid_mask, f"{prefix}_dz_dx.tif", "m/m", "Projected X elevation gradient (central difference)"),
        ("dz_dy", grad.dz_dy, grad.valid_mask, f"{prefix}_dz_dy.tif", "m/m", "Projected Y elevation gradient (central difference)"),
        ("slope", slope.slope, slope.valid_mask, f"{prefix}_slope_deg.tif", "degree", "Terrain slope angle derived from projected gradients"),
        ("aspect", aspect.aspect, aspect.valid_mask, f"{prefix}_aspect_deg.tif", "degree", "Downhill terrain aspect relative to projected grid axes (0=+Y, 90=+X, 180=-Y, 270=-X)"),
        ("roughness", roughness.roughness, roughness.valid_mask, f"{prefix}_roughness_m.tif", "metre", "Detrended 3x3 local plane RMS surface roughness"),
    ]
    geotiff_paths: dict[str, Path] = {}
    geotiff_verifications: dict[str, dict[str, Any]] = {}
    for key, arr, mask, filename, unit, desc in geotiff_specs:
        out_tif = export_geotiff(
            arr,
            mask,
            dem,
            proc_dir / filename,
            unit=unit,
            description=desc,
            band_tags={"SOURCE_DATASET": dem_path.name, "GENERATED_BY": "lunar_surface_mapping.visualization"},
        )
        geotiff_paths[key] = out_tif
        geotiff_verifications[key] = verify_geotiff(
            out_tif,
            arr,
            mask,
            dem,
            expected_unit=unit,
            expected_description=desc,
        )
    timings["geotiffs_export_and_verify_s"] = time.perf_counter() - t0

    dx_m, dy_m = dem.pixel_size
    report_path = stats_dir / f"{prefix}_terrain_analysis.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_provenance": {
            "source_file": dem_path.as_posix(),
            "filename": dem_path.name,
            "size_bytes": int(dem_path.stat().st_size),
            "sha256": _file_sha256(dem_path),
            "acquisition_record": acquisition_record,
        },
        "spatial_metadata": {
            "width": dem.width,
            "height": dem.height,
            "crs_wkt": dem.crs.to_wkt() if dem.crs else None,
            "affine_a_b_c_d_e_f": list(dem.transform)[:6],
            "pixel_size_xy_m": [float(dx_m), float(dy_m)],
            "bounds_left_bottom_right_top_m": list(dem.bounds),
            "scale": float(dem.scale),
            "offset": float(dem.offset),
        },
        "algorithm_parameters": {
            "gradient": {
                "method": "central_finite_difference",
                "coordinates": "projected_metres_north_up",
                "dx_m": float(dx_m),
                "dy_m": float(dy_m),
                "boundary_and_missing_neighbor_policy": "invalid_false_nan",
            },
            "slope": {
                "formula": "atan(hypot(dz_dx, dz_dy)) * 180 / pi",
                "unit": "degree",
                "range": [0.0, 90.0],
                "reused_gradients": True,
            },
            "aspect": {
                "formula": "(atan2(-dz_dx, -dz_dy) * 180 / pi) mod 360",
                "unit": "degree",
                "range": "[0, 360)",
                "bearing_convention": "projected_grid_axes: 0=+Y, 90=+X, 180=-Y, 270=-X (not true geographic north)",
                "flat_cell_policy": "undefined_false_nan",
                "reused_gradients": True,
            },
            "roughness": {
                "method": "detrended_local_plane_rms",
                "window_cells": [3, 3],
                "center_to_center_baseline_m": [float(2.0 * dx_m), float(2.0 * dy_m)],
                "footprint_m": [float(3.0 * dx_m), float(3.0 * dy_m)],
                "unit": "metre",
            },
        },
        "terrain_statistics": {
            "elevation_m": elev_summary,
            "dz_dx_m_per_m": dx_summary,
            "dz_dy_m_per_m": dy_summary,
            "slope_deg": slope_summary,
            "aspect_deg": aspect_summary,
            "roughness_m": rough_summary,
        },
        "geotiff_verification": geotiff_verifications,
        "outputs": {
            "maps": {k: p.as_posix() for k, p in map_paths.items()},
            "plots": {k: p.as_posix() for k, p in plot_paths.items()},
            "geotiffs": {k: p.as_posix() for k, p in geotiff_paths.items()},
            "report": report_path.as_posix(),
        },
        "timings_seconds": timings,
        "scientific_limitations": list(SCIENTIFIC_LIMITATIONS),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "rasterio": rasterio.__version__,
            "gdal": rasterio.__gdal_version__,
            "proj": rasterio.__proj_version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return TerrainProducts(
        dem=dem,
        gradient=grad,
        slope=slope,
        aspect=aspect,
        roughness=roughness,
        report=report,
        map_paths=map_paths,
        plot_paths=plot_paths,
        geotiff_paths=geotiff_paths,
        report_path=report_path,
    )
