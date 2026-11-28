"""Tests for the C++23 terrain_gradient module, RasterDEM validation, and Site04."""

import json
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, from_origin

from lunar_surface_mapping import TerrainGradient, terrain_gradient
from lunar_surface_mapping.raster import load_dem


def _numpy_gradient_reference(
    elevation: np.ndarray, valid_mask: np.ndarray, dx: float, dy: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent NumPy reference for north-up central differences (columns +X, rows -Y)."""
    rows, cols = elevation.shape
    dz_dx = np.full((rows, cols), np.nan, dtype=np.float64)
    dz_dy = np.full((rows, cols), np.nan, dtype=np.float64)
    out_valid = np.zeros((rows, cols), dtype=bool)
    if rows < 3 or cols < 3:
        return dz_dx, dz_dy, out_valid

    finite_valid = valid_mask & np.isfinite(elevation)
    interior_valid = (
        finite_valid[1:-1, 1:-1]
        & finite_valid[1:-1, :-2]
        & finite_valid[1:-1, 2:]
        & finite_valid[:-2, 1:-1]
        & finite_valid[2:, 1:-1]
    )

    z = elevation.astype(np.float64, copy=False)
    # Suppress warnings at masked/non-finite entries outside interior_valid.
    with np.errstate(invalid="ignore", over="ignore"):
        gx = (z[1:-1, 2:] - z[1:-1, :-2]) / (2.0 * dx)
        gy = (z[:-2, 1:-1] - z[2:, 1:-1]) / (2.0 * dy)

    out_valid[1:-1, 1:-1] = interior_valid
    dz_dx[1:-1, 1:-1] = np.where(interior_valid, gx, np.nan)
    dz_dy[1:-1, 1:-1] = np.where(interior_valid, gy, np.nan)
    return dz_dx, dz_dy, out_valid


def _assert_gradient_matches(
    grad: TerrainGradient,
    ref_dx: np.ndarray,
    ref_dy: np.ndarray,
    ref_valid: np.ndarray,
    *,
    rtol: float = 1e-13,
    atol: float = 1e-13,
) -> None:
    assert isinstance(grad, TerrainGradient)
    assert grad.dz_dx.dtype == np.float64
    assert grad.dz_dy.dtype == np.float64
    assert grad.valid_mask.dtype == np.bool_
    assert grad.dz_dx.shape == ref_valid.shape
    assert grad.dz_dy.shape == ref_valid.shape
    assert grad.valid_mask.shape == ref_valid.shape
    np.testing.assert_array_equal(grad.valid_mask, ref_valid)
    np.testing.assert_array_equal(np.isnan(grad.dz_dx), ~ref_valid)
    np.testing.assert_array_equal(np.isnan(grad.dz_dy), ~ref_valid)
    assert np.all(np.isfinite(grad.dz_dx[ref_valid]))
    assert np.all(np.isfinite(grad.dz_dy[ref_valid]))
    np.testing.assert_allclose(grad.dz_dx[ref_valid], ref_dx[ref_valid], rtol=rtol, atol=atol)
    np.testing.assert_allclose(grad.dz_dy[ref_valid], ref_dy[ref_valid], rtol=rtol, atol=atol)


def _write_geotiff(path: Path, values: np.ndarray, *, transform: Affine, crs: CRS | None, nodata=None) -> Path:
    with rasterio.open(
        path, "w", driver="GTiff", width=values.shape[1], height=values.shape[0],
        count=1, dtype=values.dtype, transform=transform, crs=crs, nodata=nodata,
    ) as dst:
        dst.write(values, 1)
    return path


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("constant", [0.0, -1500.25, 12345.5])
def test_constant_surfaces(dtype: type[np.floating], constant: float) -> None:
    elevation = np.full((5, 7), constant, dtype=dtype)
    mask = np.ones((5, 7), dtype=bool)
    grad = terrain_gradient(elevation, mask, dx=5.0, dy=5.0)
    expected_valid = np.zeros((5, 7), dtype=bool)
    expected_valid[1:-1, 1:-1] = True
    np.testing.assert_array_equal(grad.valid_mask, expected_valid)
    np.testing.assert_array_equal(grad.dz_dx[expected_valid], 0.0)
    np.testing.assert_array_equal(grad.dz_dy[expected_valid], 0.0)
    assert np.all(np.isnan(grad.dz_dx[~expected_valid]))
    assert np.all(np.isnan(grad.dz_dy[~expected_valid]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("slope_x", "slope_y", "dx", "dy"),
    [
        (0.25, 0.5, 5.0, 5.0),
        (-0.4, 0.3, 4.0, 10.0),
        (0.75, -0.25, 3.0, 6.0),
        (-0.125, -0.625, 8.0, 2.0),
    ],
)
def test_analytical_inclined_planes_and_signs(
    dtype: type[np.floating], slope_x: float, slope_y: float, dx: float, dy: float
) -> None:
    rows, cols = 6, 8
    transform = from_origin(100.0, 500.0, dx, dy)
    col_centers = transform.c + (np.arange(cols) + 0.5) * transform.a
    row_centers = transform.f + (np.arange(rows) + 0.5) * transform.e  # transform.e == -dy
    x_grid, y_grid = np.meshgrid(col_centers, row_centers)
    elevation = (slope_x * x_grid + slope_y * y_grid - 120.0).astype(dtype)
    mask = np.ones((rows, cols), dtype=bool)

    grad = terrain_gradient(elevation, mask, dx=dx, dy=dy)
    expected_valid = np.zeros((rows, cols), dtype=bool)
    expected_valid[1:-1, 1:-1] = True
    tol = 1e-4 if dtype is np.float32 else 1e-12
    np.testing.assert_array_equal(grad.valid_mask, expected_valid)
    np.testing.assert_allclose(grad.dz_dx[expected_valid], slope_x, rtol=tol, atol=tol)
    np.testing.assert_allclose(grad.dz_dy[expected_valid], slope_y, rtol=tol, atol=tol)


def test_analytical_quadratic_surface_exactness() -> None:
    # Central finite differences are exact for degree <= 2 polynomials.
    rows, cols = 7, 9
    dx, dy = 3.0, 7.0
    transform = from_origin(-50.0, 200.0, dx, dy)
    x_vec = transform.c + (np.arange(cols) + 0.5) * transform.a
    y_vec = transform.f + (np.arange(rows) + 0.5) * transform.e
    x, y = np.meshgrid(x_vec, y_vec)
    elevation = 0.01 * x**2 - 0.02 * y**2 + 0.005 * x * y - 1.5 * x + 2.5 * y + 10.0
    mask = np.ones((rows, cols), dtype=bool)

    grad = terrain_gradient(elevation, mask, dx=dx, dy=dy)
    exact_dx = 0.02 * x + 0.005 * y - 1.5
    exact_dy = -0.04 * y + 0.005 * x + 2.5
    interior = grad.valid_mask
    assert interior.sum() == (rows - 2) * (cols - 2)
    np.testing.assert_allclose(grad.dz_dx[interior], exact_dx[interior], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(grad.dz_dy[interior], exact_dy[interior], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (4, 9), (11, 5)])
@pytest.mark.parametrize("spacing", [(5.0, 5.0), (2.0, 5.0), (7.5, 3.0)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_rectangular_and_unequal_spacing(
    shape: tuple[int, int], spacing: tuple[float, float], dtype: type[np.floating]
) -> None:
    rng = np.random.default_rng(202608)
    elevation = rng.normal(loc=50.0, scale=300.0, size=shape).astype(dtype)
    mask = np.ones(shape, dtype=bool)
    dx, dy = spacing

    grad = terrain_gradient(elevation, mask, dx, dy)
    ref_dx, ref_dy, ref_valid = _numpy_gradient_reference(elevation, mask, dx, dy)
    _assert_gradient_matches(grad, ref_dx, ref_dy, ref_valid)


def test_default_square_spacing() -> None:
    elevation = np.arange(25, dtype=np.float64).reshape(5, 5)
    mask = np.ones((5, 5), dtype=bool)
    _assert_gradient_matches(
        terrain_gradient(elevation, mask, 5.0),
        *_numpy_gradient_reference(elevation, mask, 5.0, 5.0),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_non_contiguous_and_non_native_views(dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(808)
    base = rng.normal(loc=-100.0, scale=250.0, size=(11, 13)).astype(dtype)
    base_mask = rng.random((11, 13)) > 0.1

    views = [
        (base[::2, ::2], base_mask[::2, ::2]),
        (base.T, base_mask.T),
        (np.asfortranarray(base), np.asfortranarray(base_mask)),
        (base[::-1, ::-1], base_mask[::-1, ::-1]),
        (base[::-2, 1::2], base_mask[::-2, 1::2]),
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

    for elev_view, mask_view in views:
        grad = terrain_gradient(elev_view, mask_view, dx=4.0, dy=6.0)
        ref = _numpy_gradient_reference(elev_view, mask_view, dx=4.0, dy=6.0)
        _assert_gradient_matches(grad, *ref)


def test_boundaries_invalid_cells_and_neighbours() -> None:
    # 5x5 grid with interior 3x3; invalidate one center cell and verify diagonal independence.
    base = np.arange(25, dtype=np.float64).reshape(5, 5)
    mask = np.ones((5, 5), dtype=bool)
    mask[2, 2] = False  # Center at (2,2) invalid -> invalidates (2,2) and its 4 cardinal neighbors.

    grad = terrain_gradient(base, mask, dx=2.0, dy=4.0)
    expected_valid = np.zeros((5, 5), dtype=bool)
    # Corner interior cells (1,1), (1,3), (3,1), (3,3) only touch (2,2) diagonally, so stay valid.
    expected_valid[1, 1] = True
    expected_valid[1, 3] = True
    expected_valid[3, 1] = True
    expected_valid[3, 3] = True
    np.testing.assert_array_equal(grad.valid_mask, expected_valid)
    _assert_gradient_matches(grad, *_numpy_gradient_reference(base, mask, dx=2.0, dy=4.0))

    # Non-finite value (NaN / +inf / -inf) at center or any cardinal neighbor invalidates center.
    for r_bad, c_bad in [(1, 1), (1, 0), (1, 2), (0, 1), (2, 1)]:
        for bad_val in [np.nan, np.inf, -np.inf]:
            elev = np.zeros((3, 3), dtype=np.float32)
            elev[r_bad, c_bad] = bad_val
            g = terrain_gradient(elev, np.ones((3, 3), dtype=bool), dx=5.0, dy=5.0)
            assert not g.valid_mask[1, 1]
            assert np.isnan(g.dz_dx[1, 1]) and np.isnan(g.dz_dy[1, 1])

    # Masked-out extreme outliers outside the stencil must not affect valid interior cells.
    elev_outliers = np.zeros((5, 5), dtype=np.float64)
    mask_outliers = np.ones((5, 5), dtype=bool)
    elev_outliers[0, 0] = 1e308
    elev_outliers[4, 4] = np.nan
    mask_outliers[0, 0] = False
    mask_outliers[4, 4] = False
    g_out = terrain_gradient(elev_outliers, mask_outliers, dx=5.0, dy=5.0)
    assert g_out.valid_mask[2, 2]
    assert g_out.dz_dx[2, 2] == 0.0 and g_out.dz_dy[2, 2] == 0.0


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0), (1, 1), (1, 5), (5, 1), (2, 2), (2, 5), (5, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_and_insufficiently_sized_grids(shape: tuple[int, int], dtype: type[np.floating]) -> None:
    elevation = np.ones(shape, dtype=dtype)
    mask = np.ones(shape, dtype=bool)
    grad = terrain_gradient(elevation, mask, dx=5.0, dy=5.0)
    assert grad.dz_dx.shape == shape and grad.dz_dx.dtype == np.float64
    assert grad.dz_dy.shape == shape and grad.dz_dy.dtype == np.float64
    assert grad.valid_mask.shape == shape and grad.valid_mask.dtype == np.bool_
    assert not grad.valid_mask.any()
    assert np.all(np.isnan(grad.dz_dx))
    assert np.all(np.isnan(grad.dz_dy))


def test_invalid_dimensions_dtypes_and_pixel_spacing() -> None:
    valid_elev = np.zeros((4, 4), dtype=np.float64)
    valid_mask = np.ones((4, 4), dtype=bool)

    with pytest.raises(ValueError, match="same shape"):
        terrain_gradient(valid_elev, np.ones((4, 5), dtype=bool), dx=5.0, dy=5.0)
    with pytest.raises(ValueError, match="same shape"):
        terrain_gradient(np.empty((0, 3), dtype=np.float32), np.empty((0, 4), dtype=bool), dx=5.0, dy=5.0)

    for bad_elev, bad_mask in [
        (np.array(1.0, dtype=np.float64), np.array(True, dtype=bool)),
        (np.zeros((6,), dtype=np.float64), np.ones((6,), dtype=bool)),
        (np.zeros((1, 3, 3), dtype=np.float64), np.ones((1, 3, 3), dtype=bool)),
        (valid_elev, np.ones((16,), dtype=bool)),
    ]:
        with pytest.raises(ValueError, match="two-dimensional"):
            terrain_gradient(bad_elev, bad_mask, dx=5.0, dy=5.0)

    for bad_spacing in [0.0, -5.0, np.nan, np.inf, -np.inf]:
        with pytest.raises(ValueError, match="strictly positive"):
            terrain_gradient(valid_elev, valid_mask, dx=bad_spacing, dy=5.0)
        with pytest.raises(ValueError, match="strictly positive"):
            terrain_gradient(valid_elev, valid_mask, dx=5.0, dy=bad_spacing)

    for dtype in [np.int16, np.int32, np.float16, np.complex64, np.bool_]:
        with pytest.raises(TypeError, match="float32 or float64"):
            terrain_gradient(np.zeros((4, 4), dtype=dtype), valid_mask, dx=5.0, dy=5.0)

    for mask_dtype in [np.uint8, np.int32, np.float32]:
        with pytest.raises(TypeError, match="boolean dtype"):
            terrain_gradient(valid_elev, np.ones((4, 4), dtype=mask_dtype), dx=5.0, dy=5.0)

    with pytest.raises(TypeError):
        terrain_gradient([[1.0, 2.0, 3.0]] * 3, [[True] * 3] * 3, dx=5.0, dy=5.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        terrain_gradient(valid_elev, valid_mask)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        terrain_gradient(valid_elev, valid_mask, dx=True, dy=5.0)  # type: ignore[arg-type]


def test_numerical_overflow_and_scaled_fallback() -> None:
    # Genuine float64 overflow in gradient raises OverflowError rather than leaking inf.
    overflow_x = np.array([[0.0, 0.0, 0.0], [-1e308, 0.0, 1e308], [0.0, 0.0, 0.0]], dtype=np.float64)
    mask = np.ones((3, 3), dtype=bool)
    with pytest.raises(OverflowError, match="float64 range"):
        terrain_gradient(overflow_x, mask, dx=0.25, dy=1.0)

    tiny_spacing = np.array([[0.0, 10.0, 0.0], [0.0, 0.0, 0.0], [0.0, -10.0, 0.0]], dtype=np.float64)
    with pytest.raises(OverflowError, match="float64 range"):
        terrain_gradient(tiny_spacing, mask, dx=1.0, dy=1e-308)

    # False intermediate overflow where exact quotient is finite resolves cleanly.
    grad_mid = terrain_gradient(overflow_x, mask, dx=1.0, dy=1.0)
    assert grad_mid.valid_mask[1, 1]
    assert grad_mid.dz_dx[1, 1] == pytest.approx(1e308, rel=1e-15, abs=0.0)
    assert grad_mid.dz_dy[1, 1] == 0.0

    large_dx = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1e308], [0.0, 0.0, 0.0]], dtype=np.float64)
    grad_large_dx = terrain_gradient(large_dx, mask, dx=1e308, dy=1.0)
    assert grad_large_dx.valid_mask[1, 1]
    assert grad_large_dx.dz_dx[1, 1] == pytest.approx(0.5, rel=1e-15, abs=0.0)


def test_raster_dem_validation_and_unsupported_orientations(tmp_path: Path) -> None:
    projected_m = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m")
    north_up = from_origin(100.0, 200.0, 5.0, 10.0)
    rows, cols = 5, 6
    x = north_up.c + (np.arange(cols) + 0.5) * north_up.a
    y = north_up.f + (np.arange(rows) + 0.5) * north_up.e
    xg, yg = np.meshgrid(x, y)
    plane = (0.3 * xg - 0.2 * yg + 10.0).astype(np.float32)

    valid_path = _write_geotiff(tmp_path / "valid.tif", plane, transform=north_up, crs=projected_m)
    dem_valid = load_dem(valid_path)
    grad = terrain_gradient(dem_valid)
    assert grad.valid_mask[1:-1, 1:-1].all()
    np.testing.assert_allclose(grad.dz_dx[grad.valid_mask], 0.3, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grad.dz_dy[grad.valid_mask], -0.2, rtol=1e-5, atol=1e-5)

    with pytest.raises(TypeError, match="RasterDEM alone"):
        terrain_gradient(dem_valid, dx=5.0)  # type: ignore[call-overload]

    # Unsupported CRS: missing, geographic, and non-metre projected.
    no_crs = load_dem(_write_geotiff(tmp_path / "nocrs.tif", plane, transform=north_up, crs=None))
    with pytest.raises(ValueError, match="projected coordinate reference system"):
        terrain_gradient(no_crs)

    geog = load_dem(_write_geotiff(tmp_path / "geog.tif", plane, transform=north_up, crs=CRS.from_epsg(4326)))
    with pytest.raises(ValueError, match="projected coordinate reference system"):
        terrain_gradient(geog)

    km_crs = CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737.4 +units=km")
    dem_km = load_dem(_write_geotiff(tmp_path / "km.tif", plane, transform=north_up, crs=km_crs))
    with pytest.raises(ValueError, match="metres"):
        terrain_gradient(dem_km)

    # Unsupported orientations: rotated, sheared, south-up, west-flipped.
    for name, bad_transform in [
        ("rot", Affine(5.0, 1.0, 0.0, 0.0, -5.0, 0.0)),
        ("shear", Affine(5.0, 0.0, 0.0, 1.0, -5.0, 0.0)),
        ("southup", Affine(5.0, 0.0, 0.0, 0.0, 5.0, 0.0)),
        ("westflip", Affine(-5.0, 0.0, 0.0, 0.0, -5.0, 0.0)),
    ]:
        bad_dem = load_dem(_write_geotiff(tmp_path / f"{name}.tif", plane, transform=bad_transform, crs=projected_m))
        with pytest.raises(ValueError, match="rotated|north-up"):
            terrain_gradient(bad_dem)

    # Non-identity elevation scaling rejected.
    scaled_path = _write_geotiff(tmp_path / "scaled.tif", plane, transform=north_up, crs=projected_m)
    with rasterio.open(scaled_path, "r+") as dst:
        dst.scales = (0.5,)
    with pytest.raises(ValueError, match="elevation scaling"):
        terrain_gradient(load_dem(scaled_path))


def test_float32_avoids_full_input_float64_conversion() -> None:
    elevation = np.linspace(-100.0, 500.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    mask = np.ones((2000, 2000), dtype=bool)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        grad = terrain_gradient(elevation, mask, dx=5.0, dy=5.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert elevation.dtype == np.float32
    assert grad.valid_mask.sum() == 1998 * 1998
    # Output arrays alone are 2 * 32 MB + 4 MB = 68 MB; an extra float64 input copy would push peak ~100 MB.
    assert peak_bytes < 75_000_000


def test_site04_terrain_gradient_if_acquired() -> None:
    root = Path(__file__).resolve().parents[1]
    record_path = root / "research/documentation/lola_site04_inspection.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = root / record["file"]
    if not path.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")

    dem = load_dem(path)
    assert dem.elevation.dtype == np.float32
    grad = terrain_gradient(dem)

    assert grad.dz_dx.shape == (3200, 3200) and grad.dz_dx.dtype == np.float64
    assert grad.dz_dy.shape == (3200, 3200) and grad.dz_dy.dtype == np.float64
    assert grad.valid_mask.shape == (3200, 3200) and grad.valid_mask.dtype == np.bool_
    assert int(grad.valid_mask.sum()) == 3198 * 3198

    # Boundaries are invalid with NaN derivatives.
    assert not grad.valid_mask[0, :].any() and not grad.valid_mask[-1, :].any()
    assert not grad.valid_mask[:, 0].any() and not grad.valid_mask[:, -1].any()
    assert np.all(np.isnan(grad.dz_dx[0, :])) and np.all(np.isnan(grad.dz_dy[-1, :]))

    # Compare all 10,227,204 interior cells against independent NumPy central differences.
    ref_dx, ref_dy, ref_valid = _numpy_gradient_reference(dem.elevation, dem.valid_mask, 5.0, 5.0)
    _assert_gradient_matches(grad, ref_dx, ref_dy, ref_valid, rtol=1e-13, atol=1e-13)
