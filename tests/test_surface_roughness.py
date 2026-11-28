"""Tests for the C++23 surface_roughness module, OLS plane-fit validation, and Site04."""

import json
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin

from lunar_surface_mapping import SurfaceRoughness, elevation_statistics, surface_roughness
from lunar_surface_mapping.raster import load_dem


def _lstsq_plane_roughness_reference(
    elevation: np.ndarray, valid_mask: np.ndarray, dx: float, dy: float
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy np.linalg.lstsq plane-fitting reference over 3x3 windows."""
    rows, cols = elevation.shape
    out_roughness = np.full((rows, cols), np.nan, dtype=np.float64)
    out_valid = np.zeros((rows, cols), dtype=bool)
    if rows < 3 or cols < 3:
        return out_roughness, out_valid

    # Design matrix A for local coordinates (x_j = j * dx, y_i = -i * dy).
    j_vals = np.array([-1.0, 0.0, 1.0]) * dx
    i_vals = np.array([-1.0, 0.0, 1.0]) * (-dy)
    xj, yi = np.meshgrid(j_vals, i_vals)
    design = np.column_stack([np.ones(9, dtype=np.float64), xj.ravel(), yi.ravel()])

    z = elevation.astype(np.float64, copy=False)
    finite_valid = valid_mask & np.isfinite(z)
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            if not finite_valid[r - 1 : r + 2, c - 1 : c + 2].all():
                continue
            samples = z[r - 1 : r + 2, c - 1 : c + 2].ravel()
            centered = samples - samples[4]
            coeffs, _, _, _ = np.linalg.lstsq(design, centered, rcond=None)
            residuals = centered - design @ coeffs
            out_roughness[r, c] = math.sqrt(float(np.mean(residuals * residuals)))
            out_valid[r, c] = True
    return out_roughness, out_valid


def _vectorized_roughness_reference(
    elevation: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized NumPy orthogonal-projection reference for large grids."""
    rows, cols = elevation.shape
    out_roughness = np.full((rows, cols), np.nan, dtype=np.float64)
    out_valid = np.zeros((rows, cols), dtype=bool)
    if rows < 3 or cols < 3:
        return out_roughness, out_valid

    fv = valid_mask & np.isfinite(elevation)
    win_valid = (
        fv[:-2, :-2] & fv[:-2, 1:-1] & fv[:-2, 2:]
        & fv[1:-1, :-2] & fv[1:-1, 1:-1] & fv[1:-1, 2:]
        & fv[2:, :-2] & fv[2:, 1:-1] & fv[2:, 2:]
    )
    z = elevation.astype(np.float64, copy=False)
    zc = z[1:-1, 1:-1]
    diffs = [
        z[r0 : rows - 2 + r0 if r0 < 2 else None, c0 : cols - 2 + c0 if c0 < 2 else None] - zc
        for r0 in range(3)
        for c0 in range(3)
    ]
    with np.errstate(invalid="ignore", over="ignore"):
        mean_d = sum(diffs) / 9.0
        alpha_x = ((diffs[2] - diffs[0]) + (diffs[5] - diffs[3]) + (diffs[8] - diffs[6])) / 6.0
        alpha_y = ((diffs[0] - diffs[6]) + (diffs[1] - diffs[7]) + (diffs[2] - diffs[8])) / 6.0
        sum_sq = np.zeros_like(zc, dtype=np.float64)
        for r_off in (-1, 0, 1):
            for c_off in (-1, 0, 1):
                d = diffs[(r_off + 1) * 3 + (c_off + 1)]
                res = (d - mean_d) - c_off * alpha_x + r_off * alpha_y
                sum_sq += res * res
        rms = np.sqrt(sum_sq / 9.0)

    out_valid[1:-1, 1:-1] = win_valid
    out_roughness[1:-1, 1:-1] = np.where(win_valid, rms, np.nan)
    return out_roughness, out_valid


def _assert_roughness_matches(
    result: SurfaceRoughness,
    ref_roughness: np.ndarray,
    ref_valid: np.ndarray,
    *,
    rtol: float = 1e-12,
    atol: float = 1e-12,
) -> None:
    assert isinstance(result, SurfaceRoughness)
    assert result.roughness.dtype == np.float64
    assert result.valid_mask.dtype == np.bool_
    assert result.roughness.shape == ref_valid.shape
    assert result.valid_mask.shape == ref_valid.shape
    np.testing.assert_array_equal(result.valid_mask, ref_valid)
    np.testing.assert_array_equal(np.isnan(result.roughness), ~ref_valid)
    if ref_valid.any():
        vals = result.roughness[ref_valid]
        assert np.all(np.isfinite(vals))
        assert np.all(vals >= 0.0)
        np.testing.assert_allclose(vals, ref_roughness[ref_valid], rtol=rtol, atol=atol)


def _write_geotiff(path: Path, values: np.ndarray, *, transform: Affine, crs: CRS | None, nodata=None) -> Path:
    with rasterio.open(
        path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0],
        count=1, dtype=values.dtype, transform=transform, crs=crs, nodata=nodata,
    ) as dst:
        dst.write(values, 1)
    return path


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("constant", [0.0, -1500.25, 12345.5])
def test_constant_elevation_surfaces(dtype: type[np.floating], constant: float) -> None:
    elev = np.full((5, 7), constant, dtype=dtype)
    mask = np.ones((5, 7), dtype=bool)
    res = surface_roughness(elev, mask, dx=5.0, dy=5.0)
    expected_valid = np.zeros((5, 7), dtype=bool)
    expected_valid[1:-1, 1:-1] = True
    np.testing.assert_array_equal(res.valid_mask, expected_valid)
    np.testing.assert_array_equal(res.roughness[expected_valid], 0.0)
    assert np.all(np.isnan(res.roughness[~expected_valid]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_smooth_inclined_planes_zero_roughness(dtype: type[np.floating]) -> None:
    rows, cols = 6, 8
    dx, dy = 4.0, 10.0
    transform = from_origin(100.0, 500.0, dx, dy)
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    xg, yg = np.meshgrid(x, y)
    plane = (0.75 * xg - 0.35 * yg + 250.0).astype(dtype)
    res = surface_roughness(plane, np.ones((rows, cols), dtype=bool), dx=dx, dy=dy)
    tol = 1e-4 if dtype is np.float32 else 1e-12
    assert res.valid_mask[1:-1, 1:-1].all()
    np.testing.assert_allclose(res.roughness[res.valid_mask], 0.0, rtol=0.0, atol=tol)


@pytest.mark.parametrize("height", [9.0, -18.0])
def test_isolated_spikes_depressions_and_known_analytical_values(height: float) -> None:
    # 1. Center spike/depression: RMS = sqrt(8)/9 * |h|
    grid_center = np.zeros((3, 3), dtype=np.float64)
    grid_center[1, 1] = height
    res_center = surface_roughness(grid_center, np.ones((3, 3), dtype=bool), dx=5.0, dy=5.0)
    assert res_center.valid_mask[1, 1]
    assert res_center.roughness[1, 1] == pytest.approx(math.sqrt(8.0) / 9.0 * abs(height), rel=1e-14, abs=0.0)

    # 2. Corner spike/depression: RMS = sqrt(5)/9 * |h|
    grid_corner = np.zeros((3, 3), dtype=np.float64)
    grid_corner[0, 0] = height
    res_corner = surface_roughness(grid_corner, np.ones((3, 3), dtype=bool), dx=3.0, dy=7.0)
    assert res_corner.roughness[1, 1] == pytest.approx(math.sqrt(5.0) / 9.0 * abs(height), rel=1e-14, abs=0.0)

    # 3. Edge midpoint spike/depression: RMS = sqrt(13 / 162) * |h|
    grid_edge = np.zeros((3, 3), dtype=np.float64)
    grid_edge[0, 1] = height
    res_edge = surface_roughness(grid_edge, np.ones((3, 3), dtype=bool), dx=5.0, dy=5.0)
    assert res_edge.roughness[1, 1] == pytest.approx(math.sqrt(13.0 / 162.0) * abs(height), rel=1e-14, abs=0.0)


def test_irregular_surfaces_negative_elevations_and_large_offsets() -> None:
    rng = np.random.default_rng(202611)
    irregular = rng.normal(loc=-1500.0, scale=25.0, size=(7, 9)).astype(np.float64)
    mask = np.ones(irregular.shape, dtype=bool)
    dx, dy = 3.0, 8.0

    res = surface_roughness(irregular, mask, dx=dx, dy=dy)
    ref_lstsq, ref_valid = _lstsq_plane_roughness_reference(irregular, mask, dx=dx, dy=dy)
    _assert_roughness_matches(res, ref_lstsq, ref_valid, rtol=1e-12, atol=1e-12)

    # Large constant elevation offset (1e12) must preserve accuracy via center-cell shifting.
    shifted = 1e12 + (irregular - (-1500.0))
    res_shifted = surface_roughness(shifted, mask, dx=dx, dy=dy)
    ref_shifted, ref_shifted_valid = _lstsq_plane_roughness_reference(shifted, mask, dx=dx, dy=dy)
    _assert_roughness_matches(res_shifted, ref_shifted, ref_shifted_valid, rtol=1e-12, atol=1e-12)
    # Also agrees closely with the unshifted irregular surface (limited only by 1e12 float64 quantization).
    np.testing.assert_allclose(res_shifted.roughness[ref_valid], res.roughness[ref_valid], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (4, 9), (11, 5)])
@pytest.mark.parametrize("spacing", [(5.0, 5.0), (2.0, 5.0), (7.5, 3.0)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rectangular_unequal_spacing_and_dtypes(
    shape: tuple[int, int], spacing: tuple[float, float], dtype: type[np.floating]
) -> None:
    rng = np.random.default_rng(1100)
    elev = rng.normal(loc=-300.0, scale=150.0, size=shape).astype(dtype)
    mask = np.ones(shape, dtype=bool)
    dx, dy = spacing
    res = surface_roughness(elev, mask, dx, dy)
    ref_r, ref_v = _lstsq_plane_roughness_reference(elev, mask, dx, dy)
    _assert_roughness_matches(res, ref_r, ref_v)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_non_contiguous_and_non_native_views(dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(1111)
    base = rng.normal(loc=100.0, scale=80.0, size=(11, 13)).astype(dtype)
    base_mask = rng.random((11, 13)) > 0.1

    views = [
        (base[::2, ::2], base_mask[::2, ::2]),
        (base.T, base_mask.T),
        (np.asfortranarray(base), np.asfortranarray(base_mask)),
        (base[::-1, ::-1], base_mask[::-1, ::-1]),
        (
            np.broadcast_to(np.array([[42.0]], dtype=dtype), (5, 6)),
            np.broadcast_to(np.array([[True]], dtype=bool), (5, 6)),
        ),
        (base.astype(np.dtype(dtype).newbyteorder(">")), base_mask),
    ]

    raw = np.zeros(1 + 5 * 6 * np.dtype(dtype).itemsize, dtype=np.uint8)
    unaligned = np.ndarray((5, 6), dtype=dtype, buffer=raw, offset=1)
    unaligned[:] = base[:5, :6]
    views.append((unaligned, base_mask[:5, :6]))

    ro_elev = base.copy()
    ro_mask = base_mask.copy()
    ro_elev.flags.writeable = False
    ro_mask.flags.writeable = False
    views.append((ro_elev, ro_mask))

    for ve, vm in views:
        res = surface_roughness(ve, vm, dx=4.0, dy=6.0)
        ref_r, ref_v = _vectorized_roughness_reference(ve, vm)
        _assert_roughness_matches(res, ref_r, ref_v)


def test_invalid_cells_neighbourhoods_and_boundaries() -> None:
    # Any single masked or non-finite cell among the 9 cells (including diagonals!) invalidates center.
    for r_bad in range(3):
        for c_bad in range(3):
            elev = np.arange(9, dtype=np.float64).reshape(3, 3) ** 2
            mask = np.ones((3, 3), dtype=bool)
            mask[r_bad, c_bad] = False
            res_mask = surface_roughness(elev, mask, dx=5.0, dy=5.0)
            assert not res_mask.valid_mask[1, 1]
            assert np.isnan(res_mask.roughness[1, 1])

            for nonfinite in [np.nan, np.inf, -np.inf]:
                elev_nf = elev.copy()
                elev_nf[r_bad, c_bad] = nonfinite
                res_nf = surface_roughness(elev_nf, np.ones((3, 3), dtype=bool), dx=5.0, dy=5.0)
                assert not res_nf.valid_mask[1, 1]
                assert np.isnan(res_nf.roughness[1, 1])

    # Boundary cells on valid 5x5 grid are always invalid.
    elev5 = np.arange(25, dtype=np.float64).reshape(5, 5) ** 2
    res5 = surface_roughness(elev5, np.ones((5, 5), dtype=bool), dx=5.0)
    assert not res5.valid_mask[0, :].any() and not res5.valid_mask[-1, :].any()
    assert not res5.valid_mask[:, 0].any() and not res5.valid_mask[:, -1].any()
    assert res5.valid_mask[1:-1, 1:-1].all()


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0), (1, 1), (1, 5), (5, 1), (2, 2), (2, 5), (5, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_and_insufficiently_sized_grids(shape: tuple[int, int], dtype: type[np.floating]) -> None:
    elev = np.ones(shape, dtype=dtype)
    mask = np.ones(shape, dtype=bool)
    res = surface_roughness(elev, mask, dx=5.0, dy=5.0)
    assert res.roughness.shape == shape and res.roughness.dtype == np.float64
    assert res.valid_mask.shape == shape and res.valid_mask.dtype == np.bool_
    assert not res.valid_mask.any()
    assert np.all(np.isnan(res.roughness))


def test_invalid_dimensions_dtypes_and_unsupported_orientations(tmp_path: Path) -> None:
    valid_elev = np.zeros((4, 4), dtype=np.float64)
    valid_mask = np.ones((4, 4), dtype=bool)

    with pytest.raises(ValueError, match="same shape"):
        surface_roughness(valid_elev, np.ones((4, 5), dtype=bool), dx=5.0, dy=5.0)
    for bad_e, bad_m in [
        (np.array(1.0), np.array(True)),
        (np.zeros((6,)), np.ones((6,), dtype=bool)),
        (np.zeros((1, 3, 3)), np.ones((1, 3, 3), dtype=bool)),
    ]:
        with pytest.raises(ValueError, match="two-dimensional"):
            surface_roughness(bad_e, bad_m, dx=5.0, dy=5.0)

    for bad_spacing in [0.0, -5.0, np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError, match="strictly positive"):
            surface_roughness(valid_elev, valid_mask, dx=bad_spacing, dy=5.0)
        with pytest.raises(ValueError, match="strictly positive"):
            surface_roughness(valid_elev, valid_mask, dx=5.0, dy=bad_spacing)

    for bad_dtype in [np.int16, np.int32, np.float16, np.complex64, np.bool_]:
        with pytest.raises(TypeError, match="float32 or float64"):
            surface_roughness(np.zeros((4, 4), dtype=bad_dtype), valid_mask, dx=5.0, dy=5.0)
    with pytest.raises(TypeError, match="boolean dtype"):
        surface_roughness(valid_elev, np.ones((4, 4), dtype=np.uint8), dx=5.0, dy=5.0)
    with pytest.raises(TypeError):
        surface_roughness([[1.0] * 3] * 3, [[True] * 3] * 3, dx=5.0, dy=5.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        surface_roughness(valid_elev, valid_mask)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        surface_roughness(valid_elev, valid_mask, dx=True, dy=5.0)  # type: ignore[arg-type]

    # Unsupported RasterDEM orientations, CRS, and elevation scaling.
    projected_m = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    north_up = from_origin(100.0, 200.0, 5.0, 10.0)
    grid = np.zeros((5, 6), dtype=np.float32)

    valid_dem = load_dem(_write_geotiff(tmp_path / "valid.tif", grid, transform=north_up, crs=projected_m))
    with pytest.raises(TypeError, match="RasterDEM alone"):
        surface_roughness(valid_dem, dx=5.0)  # type: ignore[call-overload]

    no_crs = load_dem(_write_geotiff(tmp_path / "nocrs.tif", grid, transform=north_up, crs=None))
    with pytest.raises(ValueError, match="projected coordinate reference system"):
        surface_roughness(no_crs)

    geog = load_dem(_write_geotiff(tmp_path / "geog.tif", grid, transform=north_up, crs=CRS.from_epsg(4326)))
    with pytest.raises(ValueError, match="projected coordinate reference system"):
        surface_roughness(geog)

    km_crs = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737.4 +units=km")
    dem_km = load_dem(_write_geotiff(tmp_path / "km.tif", grid, transform=north_up, crs=km_crs))
    with pytest.raises(ValueError, match="metres"):
        surface_roughness(dem_km)

    for name, bad_t in [
        ("rot", Affine(5.0, 1.0, 0.0, 0.0, -5.0, 0.0)),
        ("shear", Affine(5.0, 0.0, 0.0, 1.0, -5.0, 0.0)),
        ("southup", Affine(5.0, 0.0, 0.0, 0.0, 5.0, 0.0)),
        ("westflip", Affine(-5.0, 0.0, 0.0, 0.0, -5.0, 0.0)),
    ]:
        bad_dem = load_dem(_write_geotiff(tmp_path / f"{name}.tif", grid, transform=bad_t, crs=projected_m))
        with pytest.raises(ValueError, match="rotated|north-up"):
            surface_roughness(bad_dem)

    scaled_path = _write_geotiff(tmp_path / "scaled.tif", grid, transform=north_up, crs=projected_m)
    with rasterio.open(scaled_path, "r+") as dst:
        dst.scales = (2.0,)
    with pytest.raises(ValueError, match="elevation scaling"):
        surface_roughness(load_dem(scaled_path))


def test_extreme_numerical_values_and_scaling() -> None:
    mask = np.ones((3, 3), dtype=bool)
    # Huge constant surface -> exact 0.0 without overflow.
    huge_const = np.full((3, 3), 1e308, dtype=np.float64)
    assert surface_roughness(huge_const, mask, dx=5.0, dy=5.0).roughness[1, 1] == 0.0

    # Large spike (1e200): r^2 overflows without scaling, scaled fallback resolves cleanly.
    huge_spike = np.zeros((3, 3), dtype=np.float64)
    huge_spike[1, 1] = 1e200
    res_huge = surface_roughness(huge_spike, mask, dx=5.0, dy=5.0)
    assert res_huge.valid_mask[1, 1]
    assert res_huge.roughness[1, 1] == pytest.approx(math.sqrt(8.0) / 9.0 * 1e200, rel=1e-13, abs=0.0)

    # Tiny spike (1e-200): r^2 underflows to 0.0 without scaling, scaled fallback resolves cleanly.
    tiny_spike = np.zeros((3, 3), dtype=np.float64)
    tiny_spike[1, 1] = 1e-200
    res_tiny = surface_roughness(tiny_spike, mask, dx=5.0, dy=5.0)
    assert res_tiny.valid_mask[1, 1]
    assert res_tiny.roughness[1, 1] == pytest.approx(math.sqrt(8.0) / 9.0 * 1e-200, rel=1e-13, abs=0.0)

    # Extreme +/-1e308 where z - z_center overflows, resolved via half-scaled fallback.
    extreme = np.array(
        [[1e308, 0.0, 0.0], [0.0, -1e308, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    res_ext = surface_roughness(extreme, mask, dx=5.0, dy=5.0)
    assert res_ext.valid_mask[1, 1]
    assert math.isfinite(float(res_ext.roughness[1, 1]))
    # Compare against exact scaled reference (divide by 1e308 -> multiply back by 1e308).
    expected_ext = 1e308 * float(
        _lstsq_plane_roughness_reference(extreme / 1e308, mask, dx=5.0, dy=5.0)[0][1, 1]
    )
    assert res_ext.roughness[1, 1] == pytest.approx(expected_ext, rel=1e-12, abs=0.0)

    # Worst-case +/-1.79e308 alternating values remain finite (bounded by Popoviciu's inequality).
    extreme_alt = np.full((3, 3), -1.79e308, dtype=np.float64)
    extreme_alt[0, 0] = 1.79e308
    extreme_alt[0, 2] = 1.79e308
    extreme_alt[2, 0] = 1.79e308
    extreme_alt[2, 2] = 1.79e308
    res_alt = surface_roughness(extreme_alt, mask, dx=5.0, dy=5.0)
    assert res_alt.valid_mask[1, 1] and math.isfinite(float(res_alt.roughness[1, 1]))


def test_input_preservation_and_no_float64_input_copy() -> None:
    elev = np.linspace(-500.0, 500.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    mask = np.ones((2000, 2000), dtype=bool)
    mask[::10, ::10] = False
    elev.flags.writeable = False
    mask.flags.writeable = False
    elev_snap = elev.copy()
    mask_snap = mask.copy()

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        res = surface_roughness(elev, mask, dx=5.0, dy=5.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert elev.dtype == np.float32
    np.testing.assert_array_equal(elev, elev_snap)
    np.testing.assert_array_equal(mask, mask_snap)
    # Output arrays are 8 * 4e6 + 1 * 4e6 = 36 MB; converting float32 input to float64 would add 32 MB.
    assert peak_bytes < 40_000_000
    assert res.valid_mask.sum() < 1998 * 1998


def test_load_dem_integration(tmp_path: Path) -> None:
    projected_m = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    transform = from_origin(0.0, 100.0, 4.0, 6.0)
    grid = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [2.0, 9.0, 4.0, 5.0, 6.0],
            [3.0, 4.0, 5.0, -9999.0, 7.0],
            [4.0, 5.0, 6.0, 7.0, 8.0],
        ],
        dtype=np.float32,
    )
    dem = load_dem(_write_geotiff(tmp_path / "dem.tif", grid, transform=transform, crs=projected_m, nodata=-9999.0))
    res = surface_roughness(dem)
    ref_r, ref_v = _lstsq_plane_roughness_reference(dem.elevation, dem.valid_mask, dx=4.0, dy=6.0)
    _assert_roughness_matches(res, ref_r, ref_v, rtol=1e-12, atol=1e-12)


def test_site04_surface_roughness_if_acquired() -> None:
    root = Path(__file__).resolve().parents[1]
    record_path = root / "research/documentation/lola_site04_inspection.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = root / record["file"]
    if not path.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")

    dem = load_dem(path)
    res = surface_roughness(dem)

    assert res.roughness.shape == (3200, 3200) and res.roughness.dtype == np.float64
    assert res.valid_mask.shape == (3200, 3200) and res.valid_mask.dtype == np.bool_
    assert int(res.valid_mask.sum()) == 3198 * 3198

    stats = elevation_statistics(res.roughness, res.valid_mask)
    assert stats.valid_count == 10_227_204
    assert stats.minimum >= 0.0

    ref_r, ref_v = _vectorized_roughness_reference(dem.elevation, dem.valid_mask)
    _assert_roughness_matches(res, ref_r, ref_v, rtol=1e-12, atol=1e-12)
