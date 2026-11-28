"""Tests for the C++23 terrain_slope module, gradient integration, and Site04."""

import json
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.transform import from_origin

from lunar_surface_mapping import (
    TerrainGradient,
    TerrainSlope,
    elevation_statistics,
    terrain_gradient,
    terrain_slope,
)
from lunar_surface_mapping.raster import RasterDEM, load_dem


def _numpy_slope_reference(
    dz_dx: np.ndarray, dz_dy: np.ndarray, valid_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Independent NumPy double-precision reference for slope in degrees."""
    effective_valid = valid_mask & np.isfinite(dz_dx) & np.isfinite(dz_dy)
    out_slope = np.full(dz_dx.shape, np.nan, dtype=np.float64)
    if effective_valid.any():
        gx = dz_dx.astype(np.float64, copy=False)
        gy = dz_dy.astype(np.float64, copy=False)
        with np.errstate(invalid="ignore", over="ignore"):
            angles = np.degrees(np.arctan(np.hypot(gx, gy)))
        out_slope[effective_valid] = np.minimum(90.0, angles[effective_valid])
    return out_slope, effective_valid


def _assert_slope_matches(
    result: TerrainSlope,
    ref_slope: np.ndarray,
    ref_valid: np.ndarray,
    *,
    rtol: float = 1e-13,
    atol: float = 1e-13,
) -> None:
    assert isinstance(result, TerrainSlope)
    assert result.slope.dtype == np.float64
    assert result.valid_mask.dtype == np.bool_
    assert result.slope.shape == ref_valid.shape
    assert result.valid_mask.shape == ref_valid.shape
    np.testing.assert_array_equal(result.valid_mask, ref_valid)
    np.testing.assert_array_equal(np.isnan(result.slope), ~ref_valid)
    if ref_valid.any():
        valid_values = result.slope[ref_valid]
        assert np.all(np.isfinite(valid_values))
        assert np.all((valid_values >= 0.0) & (valid_values <= 90.0))
        np.testing.assert_allclose(valid_values, ref_slope[ref_valid], rtol=rtol, atol=atol)


def test_flat_terrain_zero_degree_slope() -> None:
    gx = np.zeros((4, 6), dtype=np.float64)
    gy = np.zeros((4, 6), dtype=np.float64)
    mask = np.ones((4, 6), dtype=bool)
    res = terrain_slope(gx, gy, mask)
    np.testing.assert_array_equal(res.valid_mask, mask)
    np.testing.assert_array_equal(res.slope, 0.0)

    # Constant surface through terrain_gradient -> terrain_slope.
    flat_dem = np.full((5, 7), -1250.5, dtype=np.float32)
    grad = terrain_gradient(flat_dem, np.ones((5, 7), dtype=bool), dx=5.0, dy=5.0)
    slope_from_grad = terrain_slope(grad)
    np.testing.assert_array_equal(slope_from_grad.valid_mask, grad.valid_mask)
    np.testing.assert_array_equal(slope_from_grad.slope[grad.valid_mask], 0.0)
    assert np.all(np.isnan(slope_from_grad.slope[~grad.valid_mask]))


@pytest.mark.parametrize("angle_deg", [30.0, 45.0, 60.0])
def test_known_slope_angles_across_signs_and_axes(angle_deg: float) -> None:
    tan_theta = math.tan(math.radians(angle_deg))
    comp = tan_theta / math.sqrt(2.0)
    gx = np.array(
        [
            [tan_theta, -tan_theta, 0.0, 0.0],
            [comp, -comp, comp, -comp],
        ],
        dtype=np.float64,
    )
    gy = np.array(
        [
            [0.0, 0.0, tan_theta, -tan_theta],
            [comp, comp, -comp, -comp],
        ],
        dtype=np.float64,
    )
    mask = np.ones(gx.shape, dtype=bool)
    res = terrain_slope(gx, gy, mask)
    assert res.valid_mask.all()
    np.testing.assert_allclose(res.slope, angle_deg, rtol=1e-13, atol=1e-13)


def test_combined_gradients_and_analytical_inclined_planes() -> None:
    # 3-4-5 right triangle gradient magnitude = 5.0 -> atan(5) * 180 / pi.
    gx = np.array([[3.0, -3.0], [4.0, -4.0]], dtype=np.float64)
    gy = np.array([[4.0, 4.0], [-3.0, -3.0]], dtype=np.float64)
    res = terrain_slope(gx, gy, np.ones((2, 2), dtype=bool))
    expected_angle = math.degrees(math.atan(5.0))
    np.testing.assert_allclose(res.slope, expected_angle, rtol=1e-14, atol=1e-14)

    # Analytically defined inclined plane z(x, y) = 0.6 * x - 0.8 * y + 50.0 -> |grad| = 1.0 -> 45 deg.
    rows, cols = 6, 8
    dx, dy = 4.0, 10.0
    transform = from_origin(100.0, 500.0, dx, dy)
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    xg, yg = np.meshgrid(x, y)
    plane = 0.6 * xg - 0.8 * yg + 50.0
    dem = RasterDEM(
        elevation=plane,
        valid_mask=np.ones((rows, cols), dtype=bool),
        width=cols,
        height=rows,
        transform=transform,
        crs=CRS.from_string("+proj=stere +lat_0=-90 +lon_0=0 +R=1737400 +units=m"),
        bounds=(100.0, 440.0, 132.0, 500.0),
        pixel_size=(dx, dy),
        nodata=None,
        unit=None,
        scale=1.0,
        offset=0.0,
        description=None,
        dataset_tags={},
        band_tags={},
        block_shape=(rows, cols),
        compression=None,
        mask_flags=("all_valid",),
        color_interpretation="gray",
        overviews=[],
    )
    grad = terrain_gradient(dem)
    slope_res = terrain_slope(grad)
    assert slope_res.valid_mask[1:-1, 1:-1].all()
    np.testing.assert_allclose(slope_res.slope[slope_res.valid_mask], 45.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(1, 7), (7, 1), (3, 7), (9, 4)])
@pytest.mark.parametrize("dtypes", [(np.float32, np.float32), (np.float64, np.float64), (np.float32, np.float64)])
def test_rectangular_and_float_dtypes(
    shape: tuple[int, int], dtypes: tuple[type[np.floating], type[np.floating]]
) -> None:
    rng = np.random.default_rng(202609)
    gx = rng.normal(loc=0.0, scale=0.8, size=shape).astype(dtypes[0])
    gy = rng.normal(loc=0.0, scale=0.8, size=shape).astype(dtypes[1])
    mask = rng.random(shape) > 0.15
    res = terrain_slope(gx, gy, mask)
    ref_slope, ref_valid = _numpy_slope_reference(gx, gy, mask)
    _assert_slope_matches(res, ref_slope, ref_valid)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_non_contiguous_and_non_native_views(dtype: type[np.floating]) -> None:
    rng = np.random.default_rng(909)
    base_x = rng.normal(0.0, 1.0, size=(9, 11)).astype(dtype)
    base_y = rng.normal(0.0, 1.0, size=(9, 11)).astype(dtype)
    base_mask = rng.random((9, 11)) > 0.2

    views = [
        (base_x[::2, ::3], base_y[::2, ::3], base_mask[::2, ::3]),
        (base_x.T, base_y.T, base_mask.T),
        (np.asfortranarray(base_x), np.asfortranarray(base_y), np.asfortranarray(base_mask)),
        (base_x[::-1, ::-1], base_y[::-1, ::-1], base_mask[::-1, ::-1]),
        (
            np.broadcast_to(np.array([[0.5]], dtype=dtype), (4, 5)),
            np.broadcast_to(np.array([[-0.5]], dtype=dtype), (4, 5)),
            np.broadcast_to(np.array([[True]], dtype=bool), (4, 5)),
        ),
        (
            base_x.astype(np.dtype(dtype).newbyteorder(">")),
            base_y.astype(np.dtype(dtype).newbyteorder(">")),
            base_mask,
        ),
    ]

    itemsize = np.dtype(dtype).itemsize
    raw_x = np.zeros(1 + 4 * 5 * itemsize, dtype=np.uint8)
    raw_y = np.zeros(1 + 4 * 5 * itemsize, dtype=np.uint8)
    unaligned_x = np.ndarray((4, 5), dtype=dtype, buffer=raw_x, offset=1)
    unaligned_y = np.ndarray((4, 5), dtype=dtype, buffer=raw_y, offset=1)
    unaligned_x[:] = base_x[:4, :5]
    unaligned_y[:] = base_y[:4, :5]
    views.append((unaligned_x, unaligned_y, base_mask[:4, :5]))

    for vx, vy, vm in views:
        res = terrain_slope(vx, vy, vm)
        ref_slope, ref_valid = _numpy_slope_reference(vx, vy, vm)
        _assert_slope_matches(res, ref_slope, ref_valid)


def test_invalid_gradient_cells_and_nonfinite_inputs() -> None:
    gx = np.array(
        [
            [0.5, np.nan, np.inf, -np.inf],
            [1.0, 0.0, 0.25, 1e308],
        ],
        dtype=np.float64,
    )
    gy = np.array(
        [
            [0.5, 0.0, 0.0, 0.0],
            [np.nan, np.inf, -0.25, -np.inf],
        ],
        dtype=np.float64,
    )
    mask = np.array(
        [
            [False, True, True, True],
            [True, True, True, False],
        ],
        dtype=bool,
    )
    res = terrain_slope(gx, gy, mask)
    expected_valid = np.array([[False, False, False, False], [False, False, True, False]], dtype=bool)
    np.testing.assert_array_equal(res.valid_mask, expected_valid)
    assert np.all(np.isnan(res.slope[~expected_valid]))
    expected_angle = math.degrees(math.atan(math.hypot(0.25, -0.25)))
    assert res.slope[1, 2] == pytest.approx(expected_angle, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("shape", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_empty_arrays(shape: tuple[int, int], dtype: type[np.floating]) -> None:
    gx = np.empty(shape, dtype=dtype)
    gy = np.empty(shape, dtype=dtype)
    mask = np.empty(shape, dtype=bool)
    res = terrain_slope(gx, gy, mask)
    assert res.slope.shape == shape and res.slope.dtype == np.float64
    assert res.valid_mask.shape == shape and res.valid_mask.dtype == np.bool_


def test_mismatched_dimensions_and_invalid_inputs() -> None:
    gx = np.zeros((3, 4), dtype=np.float64)
    gy = np.zeros((3, 4), dtype=np.float64)
    mask = np.ones((3, 4), dtype=bool)

    with pytest.raises(ValueError, match="same shape"):
        terrain_slope(gx, np.zeros((4, 3), dtype=np.float64), mask)
    with pytest.raises(ValueError, match="same shape"):
        terrain_slope(gx, gy, np.ones((3, 5), dtype=bool))
    with pytest.raises(ValueError, match="same shape"):
        terrain_slope(np.empty((0, 3)), np.empty((0, 4)), np.empty((0, 3), dtype=bool))

    for bad_x, bad_y, bad_m in [
        (np.array(1.0), np.array(1.0), np.array(True)),
        (np.zeros((4,)), np.zeros((4,)), np.ones((4,), dtype=bool)),
        (np.zeros((1, 2, 2)), np.zeros((1, 2, 2)), np.ones((1, 2, 2), dtype=bool)),
        (gx, gy, np.ones((12,), dtype=bool)),
    ]:
        with pytest.raises(ValueError, match="two-dimensional"):
            terrain_slope(bad_x, bad_y, bad_m)

    for bad_dtype in [np.int16, np.int32, np.float16, np.complex64, np.bool_]:
        with pytest.raises(TypeError, match="float32 or float64"):
            terrain_slope(np.zeros((3, 4), dtype=bad_dtype), gy, mask)
        with pytest.raises(TypeError, match="float32 or float64"):
            terrain_slope(gx, np.zeros((3, 4), dtype=bad_dtype), mask)

    for mask_dtype in [np.uint8, np.int32, np.float32]:
        with pytest.raises(TypeError, match="boolean dtype"):
            terrain_slope(gx, gy, np.ones((3, 4), dtype=mask_dtype))

    with pytest.raises(TypeError):
        terrain_slope([[0.0, 0.0]], [[0.0, 0.0]], [[True, True]])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        terrain_slope(gx, gy)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        terrain_slope(TerrainGradient(gx, gy, mask), gy)  # type: ignore[call-overload]


def test_extremely_large_and_small_finite_gradients() -> None:
    # Small gradients must not underflow to 0.0 via gx^2 + gy^2; large finite gradients must not yield NaN.
    gx = np.array([[1e-200, 1e-308, 1e200, 1.5e308]], dtype=np.float64)
    gy = np.array([[1e-200, 0.0, 1e200, 1.5e308]], dtype=np.float64)
    mask = np.ones((1, 4), dtype=bool)
    res = terrain_slope(gx, gy, mask)
    assert res.valid_mask.all()
    assert res.slope[0, 0] == pytest.approx(math.degrees(math.hypot(1e-200, 1e-200)), rel=1e-13, abs=0.0)
    assert res.slope[0, 1] > 0.0
    assert res.slope[0, 1] == pytest.approx(math.degrees(1e-308), rel=1e-12, abs=0.0)
    assert res.slope[0, 2] == 90.0
    assert res.slope[0, 3] == 90.0


def test_input_preservation_and_no_unnecessary_copies() -> None:
    gx = np.linspace(-2.0, 2.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    gy = np.linspace(2.0, -2.0, 2000 * 2000, dtype=np.float32).reshape(2000, 2000)
    mask = np.ones((2000, 2000), dtype=bool)
    mask[::10, ::10] = False
    gx.flags.writeable = False
    gy.flags.writeable = False
    mask.flags.writeable = False
    gx_snapshot = gx.copy()
    gy_snapshot = gy.copy()
    mask_snapshot = mask.copy()

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()
    try:
        res = terrain_slope(gx, gy, mask)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()

    assert gx.dtype == np.float32 and gy.dtype == np.float32
    np.testing.assert_array_equal(gx, gx_snapshot)
    np.testing.assert_array_equal(gy, gy_snapshot)
    np.testing.assert_array_equal(mask, mask_snapshot)
    # Output arrays alone are 8 * 4e6 + 1 * 4e6 = 36 MB; converting float32 inputs or intermediates would inflate peak.
    assert peak_bytes < 40_000_000
    assert res.valid_mask.sum() == 2000 * 2000 - 200 * 200


def test_gradient_interface_integration() -> None:
    rows, cols = 6, 7
    transform = from_origin(0.0, 60.0, 5.0, 5.0)
    x = transform.c + (np.arange(cols) + 0.5) * transform.a
    y = transform.f + (np.arange(rows) + 0.5) * transform.e
    xg, yg = np.meshgrid(x, y)
    elev = (0.25 * xg**2 + 0.1 * yg).astype(np.float64)
    in_mask = np.ones((rows, cols), dtype=bool)
    in_mask[2, 3] = False

    grad = terrain_gradient(elev, in_mask, dx=5.0, dy=5.0)
    slope_from_nt = terrain_slope(grad)
    slope_from_args = terrain_slope(grad.dz_dx, grad.dz_dy, grad.valid_mask)
    slope_unpacked = terrain_slope(*grad)

    np.testing.assert_array_equal(slope_from_nt.valid_mask, grad.valid_mask)
    np.testing.assert_array_equal(slope_from_nt.valid_mask, slope_from_args.valid_mask)
    np.testing.assert_array_equal(slope_from_nt.valid_mask, slope_unpacked.valid_mask)
    np.testing.assert_array_equal(slope_from_nt.slope[grad.valid_mask], slope_from_args.slope[grad.valid_mask])
    np.testing.assert_array_equal(slope_from_nt.slope[grad.valid_mask], slope_unpacked.slope[grad.valid_mask])


def test_site04_terrain_slope_if_acquired() -> None:
    root = Path(__file__).resolve().parents[1]
    record_path = root / "research/documentation/lola_site04_inspection.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    path = root / record["file"]
    if not path.exists():
        pytest.skip("Site04 GeoTIFF has not been acquired")

    dem = load_dem(path)
    grad = terrain_gradient(dem)
    res = terrain_slope(grad)

    assert res.slope.shape == (3200, 3200) and res.slope.dtype == np.float64
    assert res.valid_mask.shape == (3200, 3200) and res.valid_mask.dtype == np.bool_
    assert int(res.valid_mask.sum()) == 3198 * 3198
    assert int(res.valid_mask.size - res.valid_mask.sum()) == 12_796

    stats = elevation_statistics(res.slope, res.valid_mask)
    assert stats.valid_count == 10_227_204
    assert 0.0 <= stats.minimum <= stats.maximum <= 90.0

    ref_slope, ref_valid = _numpy_slope_reference(grad.dz_dx, grad.dz_dy, grad.valid_mask)
    _assert_slope_matches(res, ref_slope, ref_valid, rtol=1e-13, atol=1e-13)
