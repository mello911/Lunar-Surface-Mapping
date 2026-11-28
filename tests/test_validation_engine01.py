"""Integrated scientific, geospatial, and system validation tests for Engine 01."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

import lunar_surface_mapping.visualization as viz
from lunar_surface_mapping import (
    elevation_statistics,
    surface_roughness,
    terrain_aspect,
    terrain_gradient,
    terrain_slope,
)
from lunar_surface_mapping.raster import RasterDEM, load_dem


def _make_dem(elevation: np.ndarray, valid_mask: np.ndarray, *, dx: float = 5.0, dy: float = 5.0) -> RasterDEM:
    rows, cols = elevation.shape
    crs = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    transform = from_origin(-100.0, 200.0, dx, dy)
    bounds = (-100.0, 200.0 - rows * dy, -100.0 + cols * dx, 200.0)
    return RasterDEM(
        elevation=elevation,
        valid_mask=valid_mask,
        width=cols,
        height=rows,
        transform=transform,
        crs=crs,
        bounds=bounds,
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


def _circular_diff(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    return np.abs(((a - b + 180.0) % 360.0) - 180.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_analytical_constant_inclined_parabolic_and_peaks(dtype: type[np.floating]) -> None:
    rows, cols = 20, 24
    dx, dy = 4.0, 6.0
    dem_x = -100.0 + (np.arange(cols) + 0.5) * dx
    dem_y = 200.0 - (np.arange(rows) + 0.5) * dy
    xg, yg = np.meshgrid(dem_x, dem_y)
    mask = np.ones((rows, cols), dtype=bool)
    tol = 1e-4 if dtype is np.float32 else 1e-11

    # 1. Constant surface.
    const = np.full((rows, cols), -850.5, dtype=dtype)
    dem_const = _make_dem(const, mask, dx=dx, dy=dy)
    stats_c = elevation_statistics(const, mask)
    grad_c = terrain_gradient(dem_const)
    slope_c = terrain_slope(grad_c)
    aspect_c = terrain_aspect(grad_c)
    rough_c = surface_roughness(dem_const)
    assert stats_c.mean == -850.5 and stats_c.variance == 0.0
    assert np.all(grad_c.dz_dx[grad_c.valid_mask] == 0.0)
    assert np.all(slope_c.slope[slope_c.valid_mask] == 0.0)
    assert not aspect_c.valid_mask.any()
    assert np.all(rough_c.roughness[rough_c.valid_mask] == 0.0)

    # 2. Inclined plane z = 0.35 * x - 0.25 * y + 120.
    plane = (0.35 * xg - 0.25 * yg + 120.0).astype(dtype)
    dem_plane = _make_dem(plane, mask, dx=dx, dy=dy)
    grad_p = terrain_gradient(dem_plane)
    slope_p = terrain_slope(grad_p)
    aspect_p = terrain_aspect(grad_p)
    rough_p = surface_roughness(dem_plane)
    exp_slope = math.degrees(math.atan(math.hypot(0.35, -0.25)))
    exp_aspect = math.degrees(math.atan2(-0.35, 0.25)) % 360.0
    np.testing.assert_allclose(grad_p.dz_dx[grad_p.valid_mask], 0.35, rtol=tol, atol=tol)
    np.testing.assert_allclose(grad_p.dz_dy[grad_p.valid_mask], -0.25, rtol=tol, atol=tol)
    np.testing.assert_allclose(slope_p.slope[slope_p.valid_mask], exp_slope, rtol=tol, atol=tol)
    assert float(np.max(_circular_diff(aspect_p.aspect[aspect_p.valid_mask], exp_aspect))) <= (1e-3 if dtype is np.float32 else 1e-10)
    np.testing.assert_allclose(rough_p.roughness[rough_p.valid_mask], 0.0, rtol=0.0, atol=tol)

    # 3. Parabolic surface z = 0.004 * x^2 - 0.002 * y^2 + 0.001 * x * y.
    parab = (0.004 * xg**2 - 0.002 * yg**2 + 0.001 * xg * yg).astype(dtype)
    dem_parab = _make_dem(parab, mask, dx=dx, dy=dy)
    grad_q = terrain_gradient(dem_parab)
    slope_q = terrain_slope(grad_q)
    aspect_q = terrain_aspect(grad_q)
    rough_q = surface_roughness(dem_parab)
    exact_dx = 0.008 * xg + 0.001 * yg
    exact_dy = -0.004 * yg + 0.001 * xg
    exact_slope = np.degrees(np.arctan(np.hypot(exact_dx, exact_dy)))
    exact_aspect = np.degrees(np.arctan2(-exact_dx, -exact_dy)) % 360.0
    v = grad_q.valid_mask
    np.testing.assert_allclose(grad_q.dz_dx[v], exact_dx[v], rtol=tol, atol=tol)
    np.testing.assert_allclose(grad_q.dz_dy[v], exact_dy[v], rtol=tol, atol=tol)
    np.testing.assert_allclose(slope_q.slope[v], exact_slope[v], rtol=tol, atol=tol)
    assert float(np.max(_circular_diff(aspect_q.aspect[aspect_q.valid_mask], exact_aspect[aspect_q.valid_mask]))) <= (1e-2 if dtype is np.float32 else 1e-9)
    # Analytical 3x3 detrended RMS for z = a*x^2 + b*y^2 + c*x*y is constant across all windows.
    # For x^2 term: r_x = a*dx^2*(j^2 - 2/3) (sum r_x^2 = 2*a^2*dx^4); y^2 term orthogonal; x*y cancels by alpha/plane? Wait: x*y -> (j*dx)*(-i*dy) has sum(xy)^2 = 4*dx^2*dy^2.
    # Check exact analytical formula for quadratic surface a*x^2 + b*y^2 + c*x*y:
    exp_rms = math.sqrt(
        (2.0 * (0.004 * dx**2) ** 2 + 2.0 * (-0.002 * dy**2) ** 2 + 4.0 * (0.001 * dx * dy) ** 2) / 9.0
    )
    np.testing.assert_allclose(rough_q.roughness[rough_q.valid_mask], exp_rms, rtol=1e-4 if dtype is np.float32 else 1e-11, atol=tol)

    # 4. Artificial peak & depression spikes and invalid-cell isolation.
    spike = np.zeros((7, 7), dtype=dtype)
    spike[3, 3] = 12.0
    spike[1, 5] = -9.0
    spike_mask = np.ones((7, 7), dtype=bool)
    spike_mask[5, 1] = False
    r_spike = surface_roughness(_make_dem(spike, spike_mask, dx=dx, dy=dy))
    assert r_spike.roughness[3, 3] == pytest.approx(math.sqrt(8.0) / 9.0 * 12.0, rel=1e-6 if dtype is np.float32 else 1e-13)
    assert not r_spike.valid_mask[4, 2]  # Touches invalid diagonal (5, 1).


def test_downsampling_alignment_bounds_and_invalid_boundary_preservation() -> None:
    # Divisible oversized grid (2000 x 2000) with max_plot_dim=1000 -> step=2 block pooling.
    rows, cols = 2000, 2000
    dx, dy = 5.0, 5.0
    elev = np.ones((rows, cols), dtype=np.float64) * 100.0
    mask = np.zeros((rows, cols), dtype=bool)
    mask[1:-1, 1:-1] = True  # All 4 outer edges invalid (including odd row 1999 & col 1999).
    dem = _make_dem(elev, mask, dx=dx, dy=dy)

    display, extent_km, step = viz._display_view_and_extent_km(elev, mask, dem, max_plot_dim=1000)
    assert step == 2
    assert display.shape == (1000, 1000)
    assert extent_km == pytest.approx((-0.1, (-100.0 + cols * dx) / 1000.0, (200.0 - rows * dy) / 1000.0, 0.2))
    # All four outer perimeter blocks must be NaN (including bottom row 999 and right col 999).
    assert np.all(np.isnan(display[0, :]))
    assert np.all(np.isnan(display[-1, :]))
    assert np.all(np.isnan(display[:, 0]))
    assert np.all(np.isnan(display[:, -1]))
    assert np.all(display[1:-1, 1:-1] == 100.0)

    # Cyclic aspect circular block averaging across 359 deg and 1 deg must average to 0 deg, not 180 deg.
    aspect_grid = np.full((2000, 2000), 359.0, dtype=np.float64)
    aspect_grid[:, 1::2] = 1.0
    asp_display, _, _ = viz._display_view_and_extent_km(
        aspect_grid, mask, dem, max_plot_dim=1000, is_cyclic_aspect=True
    )
    assert float(np.max(_circular_diff(asp_display[1:-1, 1:-1], 0.0))) < 1e-11

    # Non-divisible oversized grid (1005 x 1007) with max_plot_dim=500 preserves bounds and all edges.
    elev_odd = np.ones((1005, 1007), dtype=np.float64)
    mask_odd = np.zeros((1005, 1007), dtype=bool)
    mask_odd[1:-1, 1:-1] = True
    dem_odd = _make_dem(elev_odd, mask_odd, dx=dx, dy=dy)
    disp_odd, ext_odd, _ = viz._display_view_and_extent_km(elev_odd, mask_odd, dem_odd, max_plot_dim=500)
    assert disp_odd.shape == (500, 500)
    assert ext_odd == pytest.approx((-0.1, (-100.0 + 1007 * dx) / 1000.0, (200.0 - 1005 * dy) / 1000.0, 0.2))
    assert np.all(np.isnan(disp_odd[0, :])) and np.all(np.isnan(disp_odd[-1, :]))
    assert np.all(np.isnan(disp_odd[:, 0])) and np.all(np.isnan(disp_odd[:, -1]))


def test_single_gradient_invocation_and_reproducibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows, cols = 20, 24
    dx, dy = 5.0, 5.0
    x = -100.0 + (np.arange(cols) + 0.5) * dx
    y = 200.0 - (np.arange(rows) + 0.5) * dy
    xg, yg = np.meshgrid(x, y)
    elev = (0.3 * xg - 0.2 * yg + 5.0 * np.sin(xg / 15.0)).astype(np.float32)

    tif_path = tmp_path / "repro.tif"
    crs = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    with rasterio.open(
        tif_path, "w", driver="GTiff", width=cols, height=rows, count=1,
        dtype="float32", crs=crs, transform=from_origin(-100.0, 200.0, dx, dy), nodata=np.nan,
    ) as dst:
        dst.write(elev, 1)

    call_count = 0
    real_grad = viz.terrain_gradient

    def counted_grad(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return real_grad(*args, **kwargs)

    monkeypatch.setattr(viz, "terrain_gradient", counted_grad)

    run1 = viz.generate_terrain_outputs(
        tif_path, output_root=tmp_path / "o1", processed_dir=tmp_path / "p1", prefix="r1"
    )
    assert call_count == 1

    run2 = viz.generate_terrain_outputs(
        tif_path, output_root=tmp_path / "o2", processed_dir=tmp_path / "p2", prefix="r2"
    )
    assert call_count == 2

    # Statistical outputs and GeoTIFF arrays are reproducible across independent runs.
    assert run1.report["terrain_statistics"] == run2.report["terrain_statistics"]
    for key in ("dz_dx", "dz_dy", "slope", "aspect", "roughness"):
        rb1 = load_dem(run1.geotiff_paths[key])
        rb2 = load_dem(run2.geotiff_paths[key])
        np.testing.assert_array_equal(rb1.valid_mask, rb2.valid_mask)
        np.testing.assert_array_equal(rb1.elevation[rb1.valid_mask], rb2.elevation[rb2.valid_mask])


def test_declared_dependencies_and_site04_raw_integrity() -> None:
    root = Path(__file__).resolve().parents[1]
    reqs = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    for pkg in ("numpy", "rasterio", "pybind11", "pytest", "matplotlib"):
        assert pkg in reqs

    site04 = root / "data/raw/lola/Site04_final_adj_5mpp_surf.tif"
    if not site04.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")
    with site04.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    assert digest == "38ff70dbdf2f066c2cfa94a646c3a59d653ce7f6b4528b15fc1b43ee397ce758"
